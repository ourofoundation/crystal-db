"""Batched ORB v3 relaxation with torch-sim, one fixed recipe.

ORB v3 conservative, FIRE with a Frechet cell filter, forces to 0.02 eV/Å on
the atoms and on the cell (virial / atoms, as ASE's FrechetCellFilter counts
it), at most 400 steps per structure. Structures of any composition and size share
one GPU run; when the pool holds more atoms than ``BATCH_ATOMS`` they stream
through an in-flight batch, each converged one swapped for a waiting one.

``load_relaxer(model=PROPHET_MODEL)`` gives Prophet-OAME-MBD instead
(``crystaldb.prophet``), relaxed and scored by the same functions; it sets
its own, smaller batch sizes.

``evaluate`` and ``singlepoint`` score structures as they are, in the same
batched way:
how the shared database fills reference energies (``crystaldb.references``).

This is the recipe Matra-Genoa and GenBench relax with. GenBench scores every
model's output with it, so changing a constant here changes benchmark results:
bump ``RECIPE`` when you do.

Imports torch lazily, so the module can be imported without the GPU stack
(``pip install crystaldb[relax]`` for torch-sim and orb-models).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
from pymatgen.core import Structure

logger = logging.getLogger(__name__)

# "+cell": converged only once the cell is too. Before 2026-11-13 the recipe
# stopped on atomic forces alone, leaving cells strained (NaCl with 1.7 GPa).
RECIPE = "orb-v3-conservative-inf-mpa/fire-frechet/fmax0.02+cell/steps400"

ORB_MODEL = "orb_v3_conservative_inf_mpa"
PROPHET_MODEL = "prophet-oame-mbd"
ORB_PRECISION = "float32-high"
ORB_EDGE_METHOD = "knn_alchemi"
# Eager: with torch.compile, 256 LiFePO4 candidates relaxed in 173 s instead
# of 139 s and 64 Fe2O3 in 95 s instead of 32 s (A10G, 2026-10-15), since
# graph sizes change every step and keep recompiling.
ORB_COMPILE = False
FMAX = 0.02
MAX_STEPS = 400
# Atoms on the GPU at once. 4,000 brushed the A10G's 24 GB with sulfides
# (ORB v3 with stress needs ~5-6 MiB/atom), so this leaves headroom.
BATCH_ATOMS = 3000
STEPS_BETWEEN_SWAPS = 5
# Relaxed structures with atoms closer than this (Å) have collapsed.
MIN_DISTANCE = 0.5
# Atoms per single-point forward pass: no optimizer state, so more than a
# relaxation batch.
SINGLEPOINT_BATCH_ATOMS = 6000


def load_relaxer(device: str = "cuda", model: str = ORB_MODEL):
    """``model`` (ORB v3 conservative by default, or ``PROPHET_MODEL``)
    wrapped for torch-sim."""
    if model == PROPHET_MODEL:
        from .prophet import load_model

        return load_model(device)
    if model != ORB_MODEL:
        raise ValueError(f"Unknown model {model!r}; known: {ORB_MODEL}, {PROPHET_MODEL}")
    from orb_models.forcefield import pretrained
    from orb_models.forcefield.inference.orb_torchsim import OrbTorchSimModel

    orbff, adapter = getattr(pretrained, ORB_MODEL)(
        device=device, precision=ORB_PRECISION, compile=ORB_COMPILE
    )
    return OrbTorchSimModel(orbff, adapter, edge_method=ORB_EDGE_METHOD, device=device)


def _in_flight_batcher(model, max_atoms: float, max_iterations: int):
    import torch_sim as ts

    class _PinnedBatcher(ts.InFlightAutoBatcher):
        """In-flight autobatcher whose per-system step cap can't be overwritten.

        ``ts.optimize`` resets ``max_iterations`` from its global ``max_steps``
        and, past that, takes one step per swap, starving late systems in a
        pool larger than one batch. Pinning the cap gives every system its own
        budget (GGen's batched relaxation pins it the same way).
        """

        @property
        def max_iterations(self):
            return self._pinned_max_iterations

        @max_iterations.setter
        def max_iterations(self, value):
            if not hasattr(self, "_pinned_max_iterations"):
                self._pinned_max_iterations = value

    return _PinnedBatcher(
        model=model,
        memory_scales_with="n_atoms",
        max_memory_scaler=max_atoms,
        max_iterations=max_iterations,
    )


@dataclass
class Relaxed:
    structure: Structure
    energy_per_atom: float
    # The largest force on an atom or on the cell (eV/Å).
    fmax: float

    @property
    def converged(self) -> bool:
        return self.fmax <= FMAX * 1.05


def _state(ts_model, structures: Sequence[Structure]):
    import torch_sim as ts
    from pymatgen.io.ase import AseAtomsAdaptor

    atoms_list = [AseAtomsAdaptor.get_atoms(s) for s in structures]
    # ORB's torch-sim adapter reads charge and spin from the state.
    for atoms in atoms_list:
        atoms.info.setdefault("charge", 0.0)
        atoms.info.setdefault("spin", 1.0)
    state = ts.io.atoms_to_state(
        atoms_list,
        ts_model.device,
        ts_model.dtype,
        system_extras_map={"charge": "charge", "spin": "spin"},
    )
    return atoms_list, state


@dataclass
class Scored:
    """A structure scored as given: total energy (eV) and the largest force
    (eV/Å) on an atom or on the cell (``cell_force``)."""

    energy: float
    fmax: float


def cell_force(stress: np.ndarray, volume: float, n_atoms: int) -> float:
    """The largest force on the cell, as the relax recipe and ASE's
    FrechetCellFilter count it: the virial (stress × volume) per atom, the
    largest row norm. A strained cell can have no force on any atom (by
    symmetry) and still be far from relaxed."""
    return float(np.linalg.norm(np.asarray(stress) * volume / n_atoms, axis=1).max())


def _free_gpu_memory() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def evaluate(
    ts_model, structures: Sequence[Structure], batch_atoms: Optional[int] = None
) -> List[Optional[Scored]]:
    """Energy and max force (atoms and cell) of each structure as given, in
    input order.

    Structures go through in batches of up to ``batch_atoms`` atoms (the
    model's ``singlepoint_batch_atoms``, else ``SINGLEPOINT_BATCH_ATOMS``); a batch
    that fails is retried one structure at a time, and a structure that
    still fails (or gives a non-finite energy) gets None.
    """

    def run(batch: Sequence[Structure]) -> List[Optional[Scored]]:
        _, state = _state(ts_model, batch)
        output = ts_model(state)
        energy = output.get("energy")
        if energy is None:
            # ORB's conservative head reports its energy as "free_energy".
            energy = output["free_energy"]
        energies = energy.detach().cpu().numpy()
        forces = output["forces"].detach().cpu().numpy()
        stress = output.get("stress")
        stresses = None if stress is None else stress.detach().cpu().numpy()
        out: List[Optional[Scored]] = []
        start = 0
        for i, (structure, e) in enumerate(zip(batch, energies)):
            f = forces[start : start + len(structure)]
            start += len(structure)
            fmax = float(np.linalg.norm(f, axis=1).max()) if len(f) else 0.0
            if stresses is not None:
                fmax = max(fmax, cell_force(stresses[i], structure.volume, len(structure)))
            ok = np.isfinite(e) and np.isfinite(fmax)
            out.append(Scored(float(e), fmax) if ok else None)
        return out

    def score(batch: Sequence[Structure]) -> List[Optional[Scored]]:
        try:
            return run(batch)
        except Exception as exc:
            logger.warning("Scoring %d structure(s) failed: %s", len(batch), str(exc)[:200])
        # Retried outside the except block: the exception holds the failed
        # batch's tensors, and a CUDA out-of-memory would recur for every
        # structure while they are alive.
        _free_gpu_memory()
        if len(batch) == 1:
            return [None]
        return [r for s in batch for r in score([s])]

    batch_atoms = batch_atoms or getattr(ts_model, "singlepoint_batch_atoms", SINGLEPOINT_BATCH_ATOMS)
    order = sorted(range(len(structures)), key=lambda i: len(structures[i]))
    out: List[Optional[Scored]] = [None] * len(structures)
    batch: List[int] = []
    atoms = 0
    for i in order + [None]:
        if batch and (i is None or atoms + len(structures[i]) > batch_atoms):
            for j, r in zip(batch, score([structures[j] for j in batch])):
                out[j] = r
            batch, atoms = [], 0
        if i is not None:
            batch.append(i)
            atoms += len(structures[i])
    return out


def singlepoint(
    ts_model, structures: Sequence[Structure], batch_atoms: Optional[int] = None
) -> List[Optional[float]]:
    """Total energy (eV) of each structure as given, in input order; None on failure."""
    return [r.energy if r else None for r in evaluate(ts_model, structures, batch_atoms)]


def relax(ts_model, structures: Sequence[Structure]) -> List[Relaxed]:
    """Relax every structure in one torch-sim run, keeping input order."""
    import torch_sim as ts
    from pymatgen.io.ase import AseAtomsAdaptor

    if not structures:
        return []
    atoms_list, state = _state(ts_model, structures)

    batch_atoms = getattr(ts_model, "relax_batch_atoms", BATCH_ATOMS)
    total_atoms = sum(len(a) for a in atoms_list)
    autobatcher = False
    max_steps = MAX_STEPS
    if total_atoms > batch_atoms:
        largest = max(len(a) for a in atoms_list)
        autobatcher = _in_flight_batcher(
            ts_model,
            float(max(batch_atoms, largest)),
            max(1, MAX_STEPS // STEPS_BETWEEN_SWAPS),
        )
        # The per-structure cap lives on the autobatcher.
        max_steps = 10**9

    final = ts.optimize(
        system=state,
        model=ts_model,
        optimizer=ts.Optimizer.fire,
        max_steps=max_steps,
        steps_between_swaps=STEPS_BETWEEN_SWAPS,
        autobatcher=autobatcher,
        init_kwargs={"cell_filter": ts.CellFilter.frechet},
        convergence_fn=ts.generate_force_convergence_fn(force_tol=FMAX, include_cell_forces=True),
    )
    energies = final.energy.detach().cpu().numpy()
    fmaxes = ts.system_wise_max_force(final).detach().cpu().numpy()
    cell_forces = getattr(final, "cell_forces", None)
    if cell_forces is not None:
        cell_fmax = cell_forces.norm(dim=2).max(dim=1).values.detach().cpu().numpy()
        fmaxes = np.maximum(fmaxes, cell_fmax)
    out = []
    for i, atoms in enumerate(final.to_atoms()):
        s = AseAtomsAdaptor.get_structure(atoms)
        s = Structure(s.lattice, s.species, s.frac_coords, to_unit_cell=True)
        out.append(Relaxed(s, float(energies[i]) / len(s), float(fmaxes[i])))
    return out


def is_sane(r: Relaxed) -> bool:
    """Finite energy and forces, and no atoms collapsed onto each other."""
    if not math.isfinite(r.energy_per_atom) or not math.isfinite(r.fmax):
        return False
    if len(r.structure) < 2:
        return True
    dists = np.array(r.structure.distance_matrix)
    # Sites on top of each other are 0 apart, so mask the diagonal rather
    # than dropping zeros.
    np.fill_diagonal(dists, np.inf)
    return float(dists.min()) >= MIN_DISTANCE
