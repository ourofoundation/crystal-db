"""Structural prototypes: crystal structures with the element names removed.

Two structures share a prototype when one becomes the other by renaming
elements and scaling the cell: rock salt NaCl and MgO, say. A prototype is
stored as one anonymous structure (primitive, Niggli-reduced, one unit of
volume per atom, species relabeled by how many sites they fill), with the
structure it was first seen in as its exemplar.

Prototypes live in two Ouro datasets beside the five structure tables
(``crystaldb.ouro.OuroSharedDatabase`` opened with their ids):

- ``prototypes``: one row per prototype;
- ``prototype_members``: one row per stored structure (and COD entry),
  naming its prototype, or why it has none.

They are read and written with SQL and upserts, never through a working
copy: a prototype spans chemical systems, and copies are filled by system.

``Prototypes.check`` says whether a structure's prototype is known;
``Prototypes.assign`` records a stored structure's prototype, creating it
when it is new. ``prepare`` and ``cluster`` are the same steps for every
structure at once (``scripts/prototypes.py``).

Matching is pymatgen's StructureMatcher on the anonymous cells. It is not
transitive, so a prototype is "whatever matches its exemplar": a structure
joins the first prototype it matches, and two members of one prototype need
not match each other.
"""

from __future__ import annotations

import itertools
import json
import math
import uuid
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from .sources import is_published

# Dataset names in ``OuroSharedDatabase.datasets``.
PROTOTYPES = "prototypes"
MEMBERS = "prototype_members"

# Placeholder species, in order of how many sites each fills. Real elements
# so pymatgen accepts them; all have electronegativities, which keeps it quiet.
ANONYMOUS: Tuple[str, ...] = ("H", "Li", "Be", "B", "C", "N", "O", "F", "Na", "Mg", "Al", "Si")
# Primitive cells larger than this get no prototype: matching them is slow
# and they are 4% of the stored structures.
MAX_ATOMS = 36
# Prototypes per read request.
READ_ROWS = 2000


@dataclass(frozen=True)
class Tolerance:
    symprec: float
    ltol: float
    stol: float
    angle_tol: float


# The same prototype.
EXACT = Tolerance(0.1, 0.2, 0.3, 5.0)
# A distorted copy: symmetrized loosely, matched loosely.
DISTORTED = Tolerance(0.35, 0.25, 0.35, 7.0)
# An ordering of a simpler prototype: two species merged, then matched.
ORDERING = Tolerance(0.2, 0.22, 0.32, 6.0)

KNOWN = "known"
DISTORTED_KNOWN = "distorted"
ORDERING_OF_KNOWN = "ordering"
NEW = "new"

# Why a structure has no prototype (``prototype_members.reason``).
TOO_LARGE = "too large"
DISORDERED = "disordered"
UNREADABLE = "unreadable"


class Unsupported(ValueError):
    """The structure gets no prototype; ``reason`` is one of the above."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(detail or reason)
        self.reason = reason


# -------------------- Canonical anonymous structures --------------------


def ratio_key(counts: Iterable[int]) -> str:
    """Sorted reduced site counts: ``[4, 2] -> "1:2"``."""
    counts = [int(c) for c in counts if int(c) > 0]
    if not counts:
        return ""
    divisor = math.gcd(*counts)
    return ":".join(str(c) for c in sorted(c // divisor for c in counts))


def anonymous_formula(counts: Iterable[int]) -> str:
    """``[2, 4] -> "AB2"``: letters in order of how many sites each fills."""
    parts = ratio_key(counts).split(":") if counts else []
    return "".join(
        f"{chr(ord('A') + i)}{'' if count == '1' else count}" for i, count in enumerate(parts)
    )


@dataclass
class Canonical:
    """A structure reduced to its anonymous cell."""

    ratio_key: str
    num_atoms: int
    space_group: int
    space_group_symbol: str
    wyckoff_signature: str
    role_counts: Tuple[int, ...]
    structure: Structure

    @property
    def key(self) -> Tuple[str, int]:
        """Only structures with the same key can share a prototype."""
        return (self.ratio_key, self.num_atoms)


def _without_oxidation_states(structure: Structure) -> Structure:
    if any(getattr(sp, "oxi_state", None) is not None for sp in structure.composition):
        structure = structure.copy()
        structure.remove_oxidation_states()
    return structure


def _unit_volume(structure: Structure) -> Structure:
    out = structure.copy()
    if len(out) and out.volume > 0:
        out.scale_lattice(float(len(out)))
    return out


def _wyckoff_signature(anonymous: Structure, space_group: int, symprec: float) -> str:
    """Wyckoff letters per species, order-free: ``"136:2a|4f"``."""
    try:
        symmetrized = SpacegroupAnalyzer(anonymous, symprec=symprec).get_symmetrized_structure()
        by_role: Dict[str, List[str]] = defaultdict(list)
        for sites, letter in zip(symmetrized.equivalent_sites, symmetrized.wyckoff_symbols):
            by_role[sites[0].specie.symbol].append(str(letter))
        groups = sorted(",".join(sorted(letters)) for letters in by_role.values())
        return f"{space_group}:" + "|".join(groups)
    except Exception:
        return f"{space_group}:n{len(anonymous)}"


def canonical(structure: Structure, symprec: float = EXACT.symprec) -> Canonical:
    """``structure`` as a primitive, Niggli-reduced, unit-volume anonymous
    cell. Raises ValueError for more species than ``ANONYMOUS`` holds, and
    whatever pymatgen raises for a disordered structure."""
    clean = _without_oxidation_states(structure)
    try:
        analyzer = SpacegroupAnalyzer(clean, symprec=symprec)
        primitive = analyzer.get_primitive_standard_structure()
        number = int(analyzer.get_space_group_number())
        symbol = str(analyzer.get_space_group_symbol())
    except Exception:
        try:
            primitive = clean.get_primitive_structure()
        except Exception:
            primitive = clean.copy()
        number, symbol = 1, "P1"
    try:
        primitive = primitive.get_reduced_structure("niggli")
    except Exception:
        pass

    counts = Counter(site.specie.symbol for site in primitive)
    ordered = sorted(counts.items(), key=lambda item: (item[1], item[0]))
    if len(ordered) > len(ANONYMOUS):
        raise ValueError(f"Structure has {len(ordered)} species (more than {len(ANONYMOUS)})")
    relabel = {species: ANONYMOUS[i] for i, (species, _) in enumerate(ordered)}
    role_counts = tuple(int(count) for _, count in ordered)
    anonymous = _unit_volume(
        Structure(
            lattice=primitive.lattice.matrix.copy(),
            species=[relabel[site.specie.symbol] for site in primitive],
            coords=primitive.frac_coords.copy(),
            coords_are_cartesian=False,
        )
    )
    return Canonical(
        ratio_key=ratio_key(role_counts),
        num_atoms=len(anonymous),
        space_group=number,
        space_group_symbol=symbol,
        wyckoff_signature=_wyckoff_signature(anonymous, number, symprec),
        role_counts=role_counts,
        structure=anonymous,
    )


def _count_preserving_maps(
    species_a: Sequence[str],
    counts_a: Sequence[int],
    species_b: Sequence[str],
    counts_b: Sequence[int],
    limit: int = 24,
) -> List[Dict[str, str]]:
    """Species relabelings from a to b that keep each species' site count."""
    by_count_a: Dict[int, List[str]] = defaultdict(list)
    by_count_b: Dict[int, List[str]] = defaultdict(list)
    for species, count in zip(species_a, counts_a):
        by_count_a[count].append(species)
    for species, count in zip(species_b, counts_b):
        by_count_b[count].append(species)
    if set(by_count_a) != set(by_count_b):
        return []
    if any(len(by_count_a[count]) != len(by_count_b[count]) for count in by_count_a):
        return []
    options = []
    for count in sorted(by_count_a):
        a, b = by_count_a[count], by_count_b[count]
        options.append([tuple(zip(a, p)) for p in itertools.islice(itertools.permutations(b), limit)])
    return [
        {a: b for pairs in combo for a, b in pairs}
        for combo in itertools.islice(itertools.product(*options), limit)
    ]


@lru_cache(maxsize=8)
def _matcher(ltol: float, stol: float, angle_tol: float) -> StructureMatcher:
    return StructureMatcher(ltol=ltol, stol=stol, angle_tol=angle_tol, primitive_cell=False, scale=True)


def isomorphic(a: Structure, b: Structure, tolerance: Tolerance = EXACT) -> bool:
    """Whether two anonymous cells (``canonical(...).structure``) match
    under some relabeling of species with equal site counts."""
    if len(a) != len(b):
        return False
    # On unit-volume Niggli cells the shortest edges cannot differ this much
    # and still match within these tolerances.
    if tolerance.ltol <= 0.25 and tolerance.angle_tol <= 10.0:
        edge_a, edge_b = a.lattice.a, b.lattice.a
        if edge_a > 0 and edge_b > 0 and max(edge_a / edge_b, edge_b / edge_a) > 1.8:
            return False
    counts_a = Counter(site.specie.symbol for site in a)
    counts_b = Counter(site.specie.symbol for site in b)
    if sorted(counts_a.values()) != sorted(counts_b.values()):
        return False
    species_a, n_a = zip(*sorted(counts_a.items()))
    species_b, n_b = zip(*sorted(counts_b.items()))
    matcher = _matcher(tolerance.ltol, tolerance.stol, tolerance.angle_tol)
    for mapping in _count_preserving_maps(species_a, n_a, species_b, n_b):
        if all(old == new for old, new in mapping.items()):
            candidate = a
        else:
            candidate = Structure(
                lattice=a.lattice.matrix,
                species=[mapping[site.specie.symbol] for site in a],
                coords=a.frac_coords,
                coords_are_cartesian=False,
            )
        try:
            # Both cells are reduced already, so the matcher's own reduction
            # is skipped (ten times faster than fit()).
            s1, s2 = matcher._process_species([candidate, b])
            s1, s2, fu, s1_supercell = matcher._preprocess(s1, s2, skip_structure_reduction=True)
            if matcher._match(s1, s2, fu, s1_supercell, use_rms=False, break_on_match=True) is not None:
                return True
        except Exception:
            continue
    return False


def merged_orderings(strict: Canonical) -> List[Canonical]:
    """``strict`` with each pair of species merged into one: the simpler
    structures it would be an ordering of."""
    out: List[Canonical] = []
    roles = ANONYMOUS[: len(strict.role_counts)]
    for keep, gone in itertools.combinations(roles, 2):
        merged = strict.structure.copy()
        merged.replace_species({gone: keep})
        try:
            out.append(canonical(merged, symprec=ORDERING.symprec))
        except Exception:
            continue
    return out


def pack(structure: Structure) -> str:
    """An anonymous cell as compact JSON text (a dataset column)."""
    return json.dumps(
        {
            "lattice": np.round(structure.lattice.matrix, 6).tolist(),
            "species": [site.specie.symbol for site in structure],
            "coords": np.round(structure.frac_coords, 6).tolist(),
        },
        separators=(",", ":"),
    )


def unpack(text: str) -> Structure:
    data = json.loads(text)
    return Structure(data["lattice"], data["species"], data["coords"], coords_are_cartesian=False)


_PEARSON_SYSTEM = {
    "triclinic": "a",
    "monoclinic": "m",
    "orthorhombic": "o",
    "tetragonal": "t",
    "trigonal": "h",
    "hexagonal": "h",
    "cubic": "c",
}


def pearson_symbol(anonymous: Structure, symprec: float = EXACT.symprec) -> Optional[str]:
    """``tP6``: crystal system, centering, atoms in the conventional cell."""
    try:
        analyzer = SpacegroupAnalyzer(anonymous, symprec=symprec)
        system = _PEARSON_SYSTEM[analyzer.get_crystal_system()]
        centering = analyzer.get_space_group_symbol()[0]
        atoms = len(analyzer.get_conventional_standard_structure())
        return f"{system}{'S' if centering in 'ABC' else centering}{atoms}"
    except Exception:
        return None


# -------------------- One structure, ready to match --------------------


@dataclass
class Prepared:
    """A structure's exact and loosely symmetrized anonymous cells."""

    strict: Canonical
    loose: Optional[Canonical]


def prepare(structure: Structure) -> Prepared:
    """Raises ``Unsupported`` for a structure that gets no prototype."""
    if not structure.is_ordered:
        raise Unsupported(DISORDERED)
    try:
        strict = canonical(structure, EXACT.symprec)
    except Exception as exc:
        raise Unsupported(UNREADABLE, str(exc)) from None
    if strict.num_atoms > MAX_ATOMS:
        raise Unsupported(TOO_LARGE, f"{strict.num_atoms} atoms in the primitive cell (over {MAX_ATOMS})")
    try:
        loose: Optional[Canonical] = canonical(structure, DISTORTED.symprec)
    except Exception:
        loose = None
    return Prepared(strict, loose)


# -------------------- Prototype rows --------------------

PROTOTYPE_COLUMNS = (
    "id",
    "label",
    "anonymous_formula",
    "ratio_key",
    "num_atoms",
    "arity",
    "space_group_number",
    "space_group_symbol",
    "pearson_symbol",
    "wyckoff_signature",
    "structure",
    "loose_ratio_key",
    "loose_num_atoms",
    "loose_structure",
    "exemplar_structure_id",
    "exemplar_source",
    "exemplar_source_id",
    "exemplar_formula",
    "published",
    "experimental",
    "created_at",
)
# A member's id is its structure's id (``cod-<id>`` for a COD entry): Ouro
# makes a dataset's ``id`` column its primary key, which upserts go by.
MEMBER_COLUMNS = ("id", "prototype_id", "source", "reason")
# Indexed in the datasets: matching reads prototypes by key, and members by
# prototype.
PROTOTYPE_INDEXES = (["ratio_key", "num_atoms"], ["loose_ratio_key", "loose_num_atoms"])
MEMBER_INDEXES = (["prototype_id"],)


@dataclass
class Prototype:
    """A row of the prototypes dataset."""

    id: str
    label: str
    anonymous_formula: str
    ratio_key: str
    num_atoms: int
    arity: int
    space_group_number: int
    space_group_symbol: str
    pearson_symbol: Optional[str]
    wyckoff_signature: str
    structure: str
    loose_ratio_key: Optional[str]
    loose_num_atoms: Optional[int]
    loose_structure: Optional[str]
    exemplar_structure_id: Optional[str]
    exemplar_source: Optional[str]
    exemplar_source_id: Optional[str]
    exemplar_formula: Optional[str]
    # Some member comes from a published source: prior art, not something
    # only a generator on Ouro has made.
    published: bool = False
    # Some member was observed experimentally (its source says so).
    experimental: bool = False
    created_at: Optional[str] = None
    _cells: Dict[str, Structure] = field(default_factory=dict, repr=False, compare=False)

    @property
    def key(self) -> Tuple[str, int]:
        return (self.ratio_key, self.num_atoms)

    @property
    def loose_key(self) -> Optional[Tuple[str, int]]:
        if self.loose_structure is None or self.loose_ratio_key is None:
            return None
        return (self.loose_ratio_key, int(self.loose_num_atoms or 0))

    @property
    def cell(self) -> Structure:
        if "strict" not in self._cells:
            self._cells["strict"] = unpack(self.structure)
        return self._cells["strict"]

    @property
    def loose_cell(self) -> Optional[Structure]:
        if self.loose_structure is None:
            return None
        if "loose" not in self._cells:
            self._cells["loose"] = unpack(self.loose_structure)
        return self._cells["loose"]

    def row(self) -> Dict[str, Any]:
        return {column: getattr(self, column) for column in PROTOTYPE_COLUMNS}

    @classmethod
    def from_row(cls, row: Dict[str, Any]) -> "Prototype":
        values = {column: row.get(column) for column in PROTOTYPE_COLUMNS}
        values["published"] = bool(values["published"])
        values["experimental"] = bool(values["experimental"])
        for column in ("num_atoms", "arity", "space_group_number"):
            values[column] = int(values[column] or 0)
        return cls(**values)


def new_prototype(
    prepared: Prepared,
    *,
    structure_id: Optional[str] = None,
    source: Optional[str] = None,
    source_id: Optional[str] = None,
    formula: Optional[str] = None,
    experimental: bool = False,
) -> Prototype:
    """The prototype a structure founds, with that structure as exemplar."""
    strict, loose = prepared.strict, prepared.loose
    formula_ = anonymous_formula(strict.role_counts)
    pearson = pearson_symbol(strict.structure)
    return Prototype(
        id=uuid.uuid4().hex,
        label="_".join(str(part) for part in (formula_, pearson, strict.space_group) if part),
        anonymous_formula=formula_,
        ratio_key=strict.ratio_key,
        num_atoms=strict.num_atoms,
        arity=len(strict.role_counts),
        space_group_number=strict.space_group,
        space_group_symbol=strict.space_group_symbol,
        pearson_symbol=pearson,
        wyckoff_signature=strict.wyckoff_signature,
        structure=pack(strict.structure),
        loose_ratio_key=loose.ratio_key if loose else None,
        loose_num_atoms=loose.num_atoms if loose else None,
        loose_structure=pack(loose.structure) if loose else None,
        exemplar_structure_id=structure_id,
        exemplar_source=source,
        exemplar_source_id=source_id,
        exemplar_formula=formula,
        published=is_published(source),
        experimental=bool(experimental),
        created_at=datetime.now().isoformat(),
    )


# -------------------- Matching against prototype rows --------------------


def _same_group_first(rows: Iterable[Prototype], space_group: int) -> List[Prototype]:
    """Published prototypes first, and within them the same space group
    first: that is where a match is most likely."""
    return sorted(rows, key=lambda p: (not p.published, p.space_group_number != space_group))


def exact_match(strict: Canonical, rows: Iterable[Prototype]) -> Optional[Prototype]:
    """The prototype ``strict`` belongs to among ``rows``, if any."""
    bucket = [p for p in rows if p.key == strict.key]
    for prototype in _same_group_first(bucket, strict.space_group):
        if isomorphic(strict.structure, prototype.cell, EXACT):
            return prototype
    return None


def _distorted_match(loose: Optional[Canonical], rows: Iterable[Prototype]) -> Optional[Prototype]:
    if loose is None:
        return None
    bucket = [p for p in rows if p.loose_key == loose.key]
    for prototype in _same_group_first(bucket, loose.space_group):
        if isomorphic(loose.structure, prototype.loose_cell, DISTORTED):
            return prototype
    return None


def _ordering_match(merged: Sequence[Canonical], rows: Sequence[Prototype]) -> Optional[Prototype]:
    for parent in merged:
        bucket = [p for p in rows if p.key == parent.key]
        for prototype in _same_group_first(bucket, parent.space_group):
            if isomorphic(parent.structure, prototype.cell, ORDERING):
                return prototype
    return None


@dataclass
class PrototypeCheck:
    """How a structure's prototype compares with the stored ones.

    ``status`` is about published prototypes only: ``known`` (the same
    prototype), ``distorted`` (a distorted copy of one), ``ordering`` (an
    ordering of a simpler one: merge two of its species and it matches) or
    ``new``. ``match`` is that published prototype. ``ouro_match`` is a
    prototype only generators on Ouro have made that it equals: not prior art.
    """

    status: str
    canonical: Canonical
    match: Optional[Prototype] = None
    ouro_match: Optional[Prototype] = None

    @property
    def is_new(self) -> bool:
        return self.status == NEW


def keys_to_read(prepared: Prepared, merged: Sequence[Canonical]) -> Tuple[List[Tuple[str, int]], Optional[Tuple[str, int]]]:
    """The exact keys and the loose key whose prototypes ``classify`` reads."""
    strict_keys = list(dict.fromkeys([prepared.strict.key, *(m.key for m in merged)]))
    return strict_keys, prepared.loose.key if prepared.loose else None


def classify(prepared: Prepared, rows: Sequence[Prototype], merged: Optional[Sequence[Canonical]] = None) -> PrototypeCheck:
    """``prepared`` against prototype ``rows`` (at least those of
    ``keys_to_read``)."""
    if merged is None:
        merged = merged_orderings(prepared.strict)
    published = [p for p in rows if p.published]
    generated = [p for p in rows if not p.published]
    ouro_match = exact_match(prepared.strict, generated)
    for status, find in (
        (KNOWN, lambda: exact_match(prepared.strict, published)),
        (DISTORTED_KNOWN, lambda: _distorted_match(prepared.loose, published)),
        (ORDERING_OF_KNOWN, lambda: _ordering_match(merged, published)),
    ):
        match = find()
        if match is not None:
            return PrototypeCheck(status, prepared.strict, match, ouro_match)
    return PrototypeCheck(NEW, prepared.strict, None, ouro_match)


# -------------------- Every structure at once --------------------


@dataclass
class Entry:
    """A stored structure prepared for clustering (picklable, small)."""

    structure_id: str
    source: str
    source_id: Optional[str]
    formula: Optional[str]
    experimental: bool
    ratio_key: str
    num_atoms: int
    space_group: int
    space_group_symbol: str
    wyckoff_signature: str
    role_counts: Tuple[int, ...]
    structure: str
    loose_ratio_key: Optional[str] = None
    loose_num_atoms: Optional[int] = None
    loose_structure: Optional[str] = None

    @property
    def key(self) -> Tuple[str, int]:
        return (self.ratio_key, self.num_atoms)

    def prepared(self) -> Prepared:
        strict = Canonical(
            self.ratio_key,
            self.num_atoms,
            self.space_group,
            self.space_group_symbol,
            self.wyckoff_signature,
            tuple(self.role_counts),
            unpack(self.structure),
        )
        loose = None
        if self.loose_structure is not None:
            loose = Canonical(
                self.loose_ratio_key or "", int(self.loose_num_atoms or 0), 0, "", "", (), unpack(self.loose_structure)
            )
        return Prepared(strict, loose)


def entry(
    structure: Structure,
    *,
    structure_id: str,
    source: str,
    source_id: Optional[str] = None,
    formula: Optional[str] = None,
    experimental: bool = False,
) -> Entry:
    """Raises ``Unsupported`` like ``prepare``."""
    prepared = prepare(structure)
    strict, loose = prepared.strict, prepared.loose
    return Entry(
        structure_id=structure_id,
        source=source,
        source_id=source_id,
        formula=formula,
        experimental=bool(experimental),
        ratio_key=strict.ratio_key,
        num_atoms=strict.num_atoms,
        space_group=strict.space_group,
        space_group_symbol=strict.space_group_symbol,
        wyckoff_signature=strict.wyckoff_signature,
        role_counts=strict.role_counts,
        structure=pack(strict.structure),
        loose_ratio_key=loose.ratio_key if loose else None,
        loose_num_atoms=loose.num_atoms if loose else None,
        loose_structure=pack(loose.structure) if loose else None,
    )


def _exemplar_order(item: Entry) -> Tuple:
    """Exemplars are experimental structures where there are any, then
    published ones, then generated; ties by source and id, so a rerun
    picks the same ones."""
    return (not item.experimental, not is_published(item.source), item.source, str(item.source_id or item.structure_id))


def cluster(
    entries: Sequence[Entry], existing: Sequence[Prototype] = ()
) -> Tuple[List[Prototype], List[Dict[str, Any]]]:
    """Group one key's entries into prototypes.

    Each entry joins the first prototype whose exemplar it matches (those in
    ``existing`` first), else founds one. Returns the prototypes that are
    new or whose ``published``/``experimental`` changed, and a member row
    per entry.
    """
    warnings.filterwarnings("ignore")
    kept: List[Prototype] = list(existing)
    by_group: Dict[int, List[int]] = defaultdict(list)
    for index, prototype in enumerate(kept):
        by_group[prototype.space_group_number].append(index)
    changed: Dict[str, Prototype] = {}
    members: List[Dict[str, Any]] = []
    for item in sorted(entries, key=_exemplar_order):
        cell = unpack(item.structure)
        same = by_group.get(item.space_group, [])
        hit: Optional[Prototype] = None
        for index in itertools.chain(same, (i for i in range(len(kept)) if kept[i].space_group_number != item.space_group)):
            if isomorphic(cell, kept[index].cell, EXACT):
                hit = kept[index]
                break
        if hit is None:
            hit = new_prototype(
                item.prepared(),
                structure_id=None if item.source == "cod" else item.structure_id,
                source=item.source,
                source_id=item.source_id,
                formula=item.formula,
                experimental=item.experimental,
            )
            hit._cells["strict"] = cell
            by_group[hit.space_group_number].append(len(kept))
            kept.append(hit)
            changed[hit.id] = hit
        else:
            published = hit.published or is_published(item.source)
            experimental = hit.experimental or item.experimental
            if (published, experimental) != (hit.published, hit.experimental):
                hit.published, hit.experimental = published, experimental
                changed[hit.id] = hit
        members.append(member_row(item.structure_id, hit.id, item.source))
    return list(changed.values()), members


def member_row(structure_id: str, prototype_id: Optional[str], source: str, reason: Optional[str] = None) -> Dict[str, Any]:
    return {"id": structure_id, "prototype_id": prototype_id, "source": source, "reason": reason}


# -------------------- The datasets --------------------


def _literal(value: Any) -> str:
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return "'" + str(value).replace("'", "''") + "'"


def _keys_condition(ratio_column: str, atoms_column: str, keys: Iterable[Tuple[str, int]]) -> str:
    return " OR ".join(
        f"({ratio_column} = {_literal(ratio)} AND {atoms_column} = {int(atoms)})" for ratio, atoms in keys
    )


@dataclass
class Assignment:
    """What ``Prototypes.assign`` recorded for a stored structure."""

    prototype: Optional[Prototype]
    created: bool = False
    reason: Optional[str] = None


class Prototypes:
    """The prototypes of a shared database.

    ``store`` is a ``crystaldb.ouro.OuroSharedDatabase`` whose ``datasets``
    name the ``prototypes`` and ``prototype_members`` datasets too.
    """

    def __init__(self, store: Any):
        missing = [name for name in (PROTOTYPES, MEMBERS) if name not in store.datasets]
        if missing:
            raise ValueError(f"Dataset ids missing for: {', '.join(missing)}")
        self.store = store

    @staticmethod
    def available(store: Any) -> bool:
        """Whether ``store`` was opened with the prototype datasets."""
        return all(name in store.datasets for name in (PROTOTYPES, MEMBERS))

    def read(
        self, keys: Iterable[Tuple[str, int]] = (), loose_key: Optional[Tuple[str, int]] = None
    ) -> List[Prototype]:
        """Prototypes with one of the exact ``keys`` or the ``loose_key``."""
        conditions = []
        keys = list(keys)
        if keys:
            conditions.append(_keys_condition("ratio_key", "num_atoms", keys))
        if loose_key is not None:
            conditions.append(_keys_condition("loose_ratio_key", "loose_num_atoms", [loose_key]))
        if not conditions:
            return []
        # A common key holds thousands of prototypes, a few kB each: a page
        # at a time, each starting after the last id.
        found: List[Prototype] = []
        where = f"({' OR '.join(conditions)})"
        after = ""
        while True:
            rows = self.store.query(
                f"SELECT {', '.join(PROTOTYPE_COLUMNS)} FROM {self.store.table(PROTOTYPES)} "
                f"WHERE {where}{after} ORDER BY id LIMIT {READ_ROWS}"
            )
            found += [Prototype.from_row(row) for row in rows]
            if len(rows) < READ_ROWS:
                return found
            after = f" AND id > {_literal(rows[-1]['id'])}"

    def check(self, structure: Structure) -> PrototypeCheck:
        """Raises ``Unsupported`` for a structure that gets no prototype."""
        prepared = prepare(structure)
        merged = merged_orderings(prepared.strict)
        keys, loose_key = keys_to_read(prepared, merged)
        return classify(prepared, self.read(keys, loose_key), merged)

    def members(self, prototype_id: str) -> int:
        """How many stored structures (and COD entries) have the prototype."""
        rows = self.store.query(
            f"SELECT COUNT(*) AS n FROM {self.store.table(MEMBERS)} WHERE prototype_id = {_literal(prototype_id)}"
        )
        return int(rows[0]["n"]) if rows else 0

    def of(self, structure_id: str) -> Optional[Prototype]:
        """The prototype recorded for a stored structure."""
        rows = self.store.query(
            f"SELECT {', '.join('p.' + column for column in PROTOTYPE_COLUMNS)} "
            f"FROM {self.store.table(MEMBERS)} m JOIN {self.store.table(PROTOTYPES)} p ON p.id = m.prototype_id "
            f"WHERE m.id = {_literal(structure_id)}"
        )
        return Prototype.from_row(rows[0]) if rows else None

    def assign(
        self,
        structure: Structure,
        *,
        structure_id: str,
        source: str,
        source_id: Optional[str] = None,
        experimental: bool = False,
    ) -> Assignment:
        """Record a stored structure's prototype, creating the prototype
        when no stored one matches. Two runs adding the same new prototype
        at the same moment each create it; later structures join whichever
        is read first."""
        try:
            prepared = prepare(structure)
        except Unsupported as exc:
            self.store.upsert(MEMBERS, [member_row(structure_id, None, source, exc.reason)])
            return Assignment(None, reason=exc.reason)
        hit = exact_match(prepared.strict, self.read([prepared.strict.key]))
        created = hit is None
        if hit is None:
            hit = new_prototype(
                prepared,
                structure_id=structure_id,
                source=source,
                source_id=source_id,
                formula=structure.composition.reduced_formula,
                experimental=experimental,
            )
            self.store.upsert(PROTOTYPES, [hit.row()])
        else:
            flags = {
                "published": hit.published or is_published(source),
                "experimental": hit.experimental or bool(experimental),
            }
            if (flags["published"], flags["experimental"]) != (hit.published, hit.experimental):
                hit.published, hit.experimental = flags["published"], flags["experimental"]
                self.store.update(PROTOTYPES, [{"id": hit.id, **flags}])
        self.store.upsert(MEMBERS, [member_row(structure_id, hit.id, source)])
        return Assignment(hit, created=created)
