"""Prophet through torch-sim gives what Prophet's own ASE calculator gives.

Needs ``crystaldb[relax,prophet]`` and the weights at ``PROPHET_CHECKPOINT``
(prophet-oame-mbd.pt from huggingface.co/kairosmaterial/prophet); skipped
otherwise.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

pytest.importorskip("torch_sim")
pytest.importorskip("prophet")
CHECKPOINT = os.environ.get("PROPHET_CHECKPOINT")
pytestmark = pytest.mark.skipif(
    not CHECKPOINT or not os.path.exists(CHECKPOINT), reason="PROPHET_CHECKPOINT not set"
)

from pymatgen.core import Lattice, Structure  # noqa: E402
from pymatgen.io.ase import AseAtomsAdaptor  # noqa: E402


@pytest.fixture(scope="module")
def models():
    from prophet import KairosCalculator

    from crystaldb.relaxation import PROPHET_MODEL, load_relaxer

    return load_relaxer("cpu", model=PROPHET_MODEL), KairosCalculator(
        model_path=CHECKPOINT, use_kernel=False, device="cpu"
    )


def structures():
    rng = np.random.default_rng(0)
    fe = Structure(Lattice.cubic(2.87), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    nacl = Structure.from_spacegroup("Fm-3m", Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5] * 3])
    mnbi = Structure.from_spacegroup(
        "P6_3/mmc", Lattice.hexagonal(4.3, 6.1), ["Mn", "Bi"], [[0, 0, 0], [1 / 3, 2 / 3, 0.25]]
    )
    triclinic = Structure(
        Lattice.from_parameters(4.6, 5.2, 6.3, 80, 95, 110), ["Fe", "Co", "B", "N"], rng.random((4, 3))
    )
    for s in (fe, nacl):
        s.perturb(0.05)
        s.apply_strain([0.01, -0.02, 0.015])
    return [fe, nacl, mnbi, triclinic]


def test_batched_energies_forces_and_stress_match_the_calculator(models):
    from crystaldb.relaxation import _state

    model, calc = models
    batch = structures()
    _, state = _state(model, batch)
    out = model(state)
    start = 0
    for i, s in enumerate(batch):
        atoms = AseAtomsAdaptor.get_atoms(s)
        atoms.calc = calc
        forces = out["forces"][start : start + len(s)].numpy()
        start += len(s)
        assert float(out["energy"][i]) == pytest.approx(atoms.get_potential_energy(), abs=1e-4)
        assert np.abs(forces - atoms.get_forces()).max() < 1e-3
        assert np.abs(out["stress"][i].numpy() - atoms.get_stress(voigt=False)).max() < 1e-5


def test_unknown_elements_score_none(models):
    from crystaldb.relaxation import evaluate

    model, _ = models
    og = Structure(Lattice.cubic(3.0), ["Og"], [[0, 0, 0]])
    fe = structures()[0]
    scored = evaluate(model, [og, fe])
    assert scored[0] is None and scored[1] is not None
