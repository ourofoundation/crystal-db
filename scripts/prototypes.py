#!/usr/bin/env python3
"""
Build and publish the prototype datasets (crystaldb.prototypes).

``build`` gives every stored structure (and COD entry) its prototype:

1. it reduces each structure to its anonymous cell, in parallel, and files
   the result by matching key in ``<out>/entries``;
2. it groups each key's entries into prototypes, in parallel, and writes
   ``<out>/prototypes.jsonl.gz`` and ``<out>/members.jsonl.gz``.

Step 1 is most of the work (two symmetry analyses per structure) and picks up
where it stopped when run again with the same ``--out``. ``publish`` creates
the two Ouro datasets from those files, or upserts into existing ones.

Usage:
    # a local copy of the structures with their geometries
    python scripts/prototypes.py build --database structures.db --out prototypes
    # with COD's experimental structures (OURO_API_KEY in the environment)
    python scripts/prototypes.py build --database structures.db --cod-dataset <id> --out prototypes
    # a quick look at a slice
    python scripts/prototypes.py build --database structures.db --out sample --limit 20000

    python scripts/prototypes.py publish --out prototypes --create --org-id <org> --team-id <team>
    python scripts/prototypes.py publish --out prototypes --prototypes <id> --members <id>
"""

import argparse
import gzip
import json
import logging
import pickle
import sys
import time
import warnings
import zlib
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))

from crystaldb.database import StructureDatabase, decompress_cif
from crystaldb.prototypes import (
    MEMBER_COLUMNS,
    MEMBER_INDEXES,
    PROTOTYPE_COLUMNS,
    PROTOTYPE_INDEXES,
    UNREADABLE,
    Entry,
    Unsupported,
    cluster,
    entry,
    member_row,
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

# Entries are filed into this many files by key, so step 2 never holds more
# than a few keys' entries at once.
PARTITIONS = 512
CHUNK = 500

PROTOTYPES_NAME = "Crystal DB: structural prototypes"
PROTOTYPES_DESCRIPTION = """Every structural prototype found in Ouro's crystal database: the distinct arrangements of atoms left when element names are removed and cells are scaled to the same volume per atom. One row per prototype.

- `structure` is the anonymous cell (primitive, Niggli-reduced, one unit of volume per atom) as JSON: lattice, placeholder species ordered by how many sites each fills, fractional coordinates. `loose_structure` is the same cell symmetrized loosely, for matching distorted copies.
- `ratio_key` and `num_atoms` are the matching key: only structures with the same reduced site counts and primitive cell size can share a prototype.
- `exemplar_*` is the structure the prototype was first assigned from: an experimental one where there is any, then a published one.
- `published` is false for prototypes only generators on Ouro have made; `experimental` is true when a member was observed experimentally.

Prototypes cover primitive cells of up to 36 atoms. The Crystal DB prototype route checks structures against these rows."""
MEMBERS_NAME = "Crystal DB: prototype members"
MEMBERS_DESCRIPTION = """The prototype of each structure in Ouro's crystal database and each Crystallography Open Database entry with a CIF. `id` is the structure's id in the crystal database (`cod-<id>` for a COD entry). `prototype_id` is null where a structure has none, and `reason` says why (too large, disordered, unreadable)."""


def _partition(key: Tuple[str, int]) -> int:
    return zlib.crc32(f"{key[0]}|{key[1]}".encode()) % PARTITIONS


# -------------------- Step 1: anonymous cells --------------------

_worker_db: Optional[StructureDatabase] = None


def _init_worker(path: Optional[str]) -> None:
    global _worker_db
    warnings.filterwarnings("ignore")
    logging.getLogger("crystaldb.database").setLevel(logging.ERROR)
    if path:
        _worker_db = StructureDatabase(path, readonly=True)


def _prepare(rows: List[Tuple[str, str, Optional[str], Optional[str], bool, Optional[str]]]):
    """Entries and no-prototype member rows of (id, source, source id,
    formula, experimental, cif) rows."""
    from pymatgen.core import Structure

    entries: List[Entry] = []
    skipped: List[Dict[str, Any]] = []
    for structure_id, source, source_id, formula, experimental, cif in rows:
        try:
            structure = Structure.from_str(cif, fmt="cif")
        except Exception:
            skipped.append(member_row(structure_id, None, source, UNREADABLE))
            continue
        try:
            entries.append(
                entry(
                    structure,
                    structure_id=structure_id,
                    source=source,
                    source_id=source_id,
                    formula=formula,
                    experimental=experimental,
                )
            )
        except Unsupported as exc:
            skipped.append(member_row(structure_id, None, source, exc.reason))
    return entries, skipped


def _prepare_stored(ids: List[str]):
    """``_prepare`` for stored structures, read in the worker."""
    marks = ",".join("?" * len(ids))
    rows = _worker_db.conn.execute(
        f"""
        SELECT s.id, COALESCE(s.source, 'ggen') AS source, s.source_id, s.reduced_formula,
            json_extract(s.metadata, '$.experimental') AS experimental,
            COALESCE(
                (SELECT g.cif FROM geometries g WHERE g.structure_id = s.id AND g.kind = 'source'),
                (SELECT g.cif FROM geometries g WHERE g.structure_id = s.id ORDER BY g.kind LIMIT 1)
            ) AS cif
        FROM structures s WHERE s.id IN ({marks})
        """,
        ids,
    ).fetchall()
    return _prepare(
        [
            (r["id"], r["source"], r["source_id"], r["reduced_formula"], bool(r["experimental"]), decompress_cif(r["cif"]))
            for r in rows
            if r["cif"] is not None
        ]
    )


def _cod_rows(dataset_id: str, limit: Optional[int]) -> Iterator[List[Tuple]]:
    """COD's ordered inorganic entries with a CIF, a chunk at a time."""
    from ouro import Ouro

    from crystaldb.cod import CodDataset

    cod = CodDataset(Ouro(), dataset_id)
    last, sent = 0, 0
    while True:
        rows = cod.query(
            f"SELECT id, reduced_formula, experimental, cif FROM {cod.table} "
            f"WHERE cif IS NOT NULL AND id > {last} ORDER BY id LIMIT {CHUNK}"
        )
        if not rows or (limit and sent >= limit):
            return
        last = int(rows[-1]["id"])
        sent += len(rows)
        yield [
            (f"cod-{r['id']}", "cod", str(r["id"]), r["reduced_formula"], bool(r["experimental"]), r["cif"])
            for r in rows
        ]


class _Filed:
    """Entries appended to their key's partition file, and what is done."""

    def __init__(self, out: Path):
        self.directory = out / "entries"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.done_path = out / "done.txt"
        self.done = set(self.done_path.read_text().split()) if self.done_path.exists() else set()
        self.skipped_path = out / "skipped.jsonl"

    def path(self, partition: int) -> Path:
        return self.directory / f"{partition:04d}.pkl"

    def add(self, name: str, entries: List[Entry], skipped: List[Dict[str, Any]]) -> None:
        by_partition: Dict[int, List[Entry]] = defaultdict(list)
        for item in entries:
            by_partition[_partition(item.key)].append(item)
        for partition, items in by_partition.items():
            with open(self.path(partition), "ab") as handle:
                pickle.dump(items, handle, protocol=pickle.HIGHEST_PROTOCOL)
        if skipped:
            with open(self.skipped_path, "a") as handle:
                handle.writelines(json.dumps(row) + "\n" for row in skipped)
        # A chunk interrupted before this line is filed again; step 2 keeps
        # one entry per structure.
        with open(self.done_path, "a") as handle:
            handle.write(name + "\n")
        self.done.add(name)

    def read(self, partition: int) -> List[Entry]:
        path = self.path(partition)
        if not path.exists():
            return []
        by_id: Dict[str, Entry] = {}
        with open(path, "rb") as handle:
            while True:
                try:
                    for item in pickle.load(handle):
                        by_id[item.structure_id] = item
                except EOFError:
                    break
        return list(by_id.values())


def prepare_all(args, filed: _Filed) -> None:
    db = StructureDatabase(args.database, readonly=True)
    ids = [row[0] for row in db.conn.execute("SELECT id FROM structures WHERE is_valid = 1 ORDER BY id")]
    db.close()
    if args.limit:
        ids = ids[: args.limit]
    chunks = [ids[i : i + CHUNK] for i in range(0, len(ids), CHUNK)]
    todo = [(f"s{index}", chunk) for index, chunk in enumerate(chunks) if f"s{index}" not in filed.done]
    logger.info(f"{len(ids):,} stored structures; {len(todo):,} of {len(chunks):,} chunks to reduce")

    started = time.time()
    counts: Counter = Counter()
    with Pool(args.workers, initializer=_init_worker, initargs=(args.database,)) as pool:
        names = [name for name, _ in todo]
        results = pool.imap(_prepare_stored, (chunk for _, chunk in todo), chunksize=1)
        for done, (name, (entries, skipped)) in enumerate(zip(names, results), 1):
            filed.add(name, entries, skipped)
            counts["entries"] += len(entries)
            counts.update(row["reason"] for row in skipped)
            if done % 200 == 0 or done == len(todo):
                rate = done * CHUNK / max(time.time() - started, 1e-9)
                logger.info(f"  {done:,}/{len(todo):,} chunks, {rate:,.0f} structures/s, {dict(counts)}")

        if args.cod_dataset:
            sent = 0
            for index, rows in enumerate(_cod_rows(args.cod_dataset, args.limit)):
                name = f"c{rows[0][0]}"
                if name in filed.done:
                    continue
                parts = [rows[i : i + 50] for i in range(0, len(rows), 50)]
                entries, skipped = [], []
                for part_entries, part_skipped in pool.imap(_prepare, parts):
                    entries += part_entries
                    skipped += part_skipped
                filed.add(name, entries, skipped)
                sent += len(rows)
            logger.info(f"  {sent:,} COD entries reduced")


# -------------------- Step 2: prototypes --------------------


def _cluster_partition(args: Tuple[str, int]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]:
    out, partition = args
    by_key: Dict[Tuple[str, int], List[Entry]] = defaultdict(list)
    for item in _Filed(Path(out)).read(partition):
        by_key[item.key].append(item)
    prototypes: List[Dict[str, Any]] = []
    members: List[Dict[str, Any]] = []
    for key in sorted(by_key):
        found, rows = cluster(by_key[key])
        prototypes += [prototype.row() for prototype in found]
        members += rows
    return prototypes, members, len(by_key)


def cluster_all(args, filed: _Filed) -> None:
    out = Path(args.out)
    started = time.time()
    totals: Counter = Counter()
    with (
        gzip.open(out / "prototypes.jsonl.gz", "wt") as prototypes_file,
        gzip.open(out / "members.jsonl.gz", "wt") as members_file,
        Pool(args.workers, initializer=_init_worker, initargs=(None,)) as pool,
    ):
        work = [(str(out), partition) for partition in range(PARTITIONS)]
        for done, (prototypes, members, keys) in enumerate(pool.imap_unordered(_cluster_partition, work), 1):
            prototypes_file.writelines(json.dumps(row) + "\n" for row in prototypes)
            members_file.writelines(json.dumps(row) + "\n" for row in members)
            totals["prototypes"] += len(prototypes)
            totals["members"] += len(members)
            totals["keys"] += keys
            totals["published"] += sum(row["published"] for row in prototypes)
            totals["experimental"] += sum(row["experimental"] for row in prototypes)
            if done % 64 == 0 or done == PARTITIONS:
                logger.info(f"  {done}/{PARTITIONS} partitions, {dict(totals)}, {time.time() - started:.0f}s")
        if filed.skipped_path.exists():
            seen = set()
            for line in filed.skipped_path.read_text().splitlines():
                row = json.loads(line)
                if row["id"] not in seen:
                    seen.add(row["id"])
                    members_file.write(line + "\n")
            totals["without a prototype"] = len(seen)
    logger.info(f"Wrote {out}/prototypes.jsonl.gz and members.jsonl.gz: {dict(totals)}")


def build(args) -> None:
    filed = _Filed(Path(args.out))
    prepare_all(args, filed)
    cluster_all(args, filed)


# -------------------- Publishing --------------------


def _rows(path: Path) -> List[Dict[str, Any]]:
    with gzip.open(path, "rt") as handle:
        return [json.loads(line) for line in handle]


def _frame(rows: List[Dict[str, Any]], columns: Tuple[str, ...]):
    import pandas as pd

    frame = pd.DataFrame(rows, columns=list(columns))
    for column in ("num_atoms", "arity", "space_group_number", "loose_num_atoms"):
        if column in frame:
            frame[column] = frame[column].astype("Int64")
    for column in ("published", "experimental"):
        if column in frame:
            frame[column] = frame[column].astype(bool)
    return frame


def publish(args) -> None:
    from ouro import Ouro

    from crystaldb.prototypes import MEMBERS, PROTOTYPES

    out = Path(args.out)
    prototypes = _rows(out / "prototypes.jsonl.gz")
    members = _rows(out / "members.jsonl.gz")
    ouro = Ouro()
    ids = {PROTOTYPES: args.prototypes, MEMBERS: args.members}
    started = time.time()
    if args.create:
        # Each dataset starts from its first rows (which set its columns'
        # types); the rest are upserted below.
        for name, title, description, rows, columns, indexes in (
            (PROTOTYPES, PROTOTYPES_NAME, PROTOTYPES_DESCRIPTION, prototypes, PROTOTYPE_COLUMNS, PROTOTYPE_INDEXES),
            (MEMBERS, MEMBERS_NAME, MEMBERS_DESCRIPTION, members, MEMBER_COLUMNS, MEMBER_INDEXES),
        ):
            dataset = ouro.datasets.create(
                name=title,
                visibility=args.visibility,
                data=_frame(rows[: args.batch], columns),
                description=description,
                indexes=[list(index) for index in indexes],
                org_id=args.org_id,
                team_id=args.team_id,
            )
            ids[name] = str(dataset.id)
            logger.info(f"Created {name}: {dataset.id}")
    for name, rows, columns in ((PROTOTYPES, prototypes, PROTOTYPE_COLUMNS), (MEMBERS, members, MEMBER_COLUMNS)):
        rest = rows[args.batch :] if args.create else rows
        for start in range(0, len(rest), args.batch):
            ouro.datasets.update(ids[name], data=_frame(rest[start : start + args.batch], columns), data_mode="upsert")
            logger.info(f"  {name}: {min(start + args.batch, len(rest)):,}/{len(rest):,} rows sent")
    logger.info(
        f"Published {len(prototypes):,} prototypes and {len(members):,} members in {time.time() - started:.0f}s: "
        f"{json.dumps(ids)}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    b = commands.add_parser("build", help="Assign every structure its prototype")
    b.add_argument("--database", required=True, help="Local copy of the structures, with geometries")
    b.add_argument("--cod-dataset", help="COD dataset id, to include its entries")
    b.add_argument("--out", required=True, help="Directory for the entries and the row files")
    b.add_argument("--limit", type=int, default=None, help="Only the first N structures (and COD entries)")
    b.add_argument("--workers", type=int, default=8)

    p = commands.add_parser("publish", help="Create or refresh the Ouro datasets")
    p.add_argument("--out", required=True)
    p.add_argument("--create", action="store_true")
    p.add_argument("--prototypes", help="Existing prototypes dataset id")
    p.add_argument("--members", help="Existing members dataset id")
    p.add_argument("--org-id")
    p.add_argument("--team-id")
    p.add_argument("--visibility", default="private")
    p.add_argument("--batch", type=int, default=20_000)

    args = parser.parse_args()
    if args.command == "publish" and not args.create and not (args.prototypes and args.members):
        parser.error("publish needs --create, or --prototypes and --members")
    build(args) if args.command == "build" else publish(args)


if __name__ == "__main__":
    main()
