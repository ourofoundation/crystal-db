"""The relax recipe's cell force, measured the way ASE's FrechetCellFilter does."""

from __future__ import annotations

import numpy as np
import pytest

ase = pytest.importorskip("ase")

from ase.build import bulk  # noqa: E402
from ase.calculators.emt import EMT  # noqa: E402
from ase.filters import FrechetCellFilter  # noqa: E402

from crystaldb.relaxation import cell_force  # noqa: E402


@pytest.mark.parametrize("a", [3.4, 3.6, 3.9])
def test_cell_force_matches_frechet_cell_filter(a):
    atoms = bulk("Cu", "fcc", a=a, cubic=True)
    atoms.calc = EMT()
    # Atomic forces vanish by symmetry; only the cell is off equilibrium.
    assert np.abs(atoms.get_forces()).max() < 1e-8
    frechet = FrechetCellFilter(atoms).get_forces()[len(atoms):]
    expected = float(np.linalg.norm(frechet, axis=1).max())
    stress = atoms.get_stress(voigt=False)
    assert cell_force(stress, atoms.get_volume(), len(atoms)) == pytest.approx(expected, rel=1e-6)
