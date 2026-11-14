"""Prophet as a torch-sim model, so it relaxes and scores through
``crystaldb.relaxation`` like Orb v3.

Prophet (Kairos Materials, https://github.com/kairosmaterial/prophet) ships an
ASE calculator only. Its network already takes a batch of graphs (one cell
per graph, a node-to-graph index, stress from the strain derivative), so this
wrapper builds that batch from a torch-sim state with torch-sim's own
neighbor list and returns energies, forces and stresses per system.

The checkpoint is Prophet-OAME-MBD, the one Kairos submitted to Matbench
Discovery: fine-tuned on MPtrj and sAlex so its energies sit on the Materials
Project reference, which MP2020 corrections and the PBE hulls assume. The
spin model (Prophet-V1-Mag) is a different network on a different energy
reference and is not a hull surface.

Conventions, checked against ``prophet.KairosCalculator``: torch-sim's pair
vector is ``pos[j] - pos[i] + shift @ cell`` for a pair ``(i, j)``; Prophet's
is ``pos[edge_index[0]] - pos[edge_index[1]] + shift @ cell``, so
``edge_index = (j, i)``. Both take row-vector cells and report stress as
``(1/V) dE/dε``.

Needs ``pip install crystaldb[prophet]`` (prophet-mlip, e3nn, torch_geometric,
matscipy). The weights (CC BY 4.0) come from Hugging Face on first use, or
from ``PROPHET_CHECKPOINT`` when that points at a local file.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional

HF_REPO = "kairosmaterial/prophet"
CHECKPOINT = "prophet-oame-mbd.pt"
# Prophet is a 62M-parameter, lmax 4 network with a 7 Å outer cutoff. Measured
# on an L4 (2026-11-13), energy + forces + stress take 62 MiB/atom (NaCl),
# 89 (bcc Fe) and 122 (Fe2B), linear in atoms, at ~30-40 atoms/s. These caps
# fit a 48 GB GPU (L40S) with room for denser cells; a 24 GB card needs about
# half. A single structure larger than the cap still runs, alone.
RELAX_BATCH_ATOMS = 250
SINGLEPOINT_BATCH_ATOMS = 300


def checkpoint_path(path: Optional[str] = None) -> str:
    """A local copy of the Prophet-OAME-MBD weights."""
    path = path or os.environ.get("PROPHET_CHECKPOINT")
    if path:
        return path
    from huggingface_hub import hf_hub_download

    return hf_hub_download(HF_REPO, CHECKPOINT)


def load_model(device: str = "cuda", path: Optional[str] = None):
    """Prophet-OAME-MBD wrapped for torch-sim."""
    import torch
    from prophet.model import load_model as load_network

    network, config = load_network(checkpoint_path(path), use_kernel=False)
    return ProphetTorchSimModel(network, config, device=torch.device(device))


@lru_cache(maxsize=None)
def _model_class():
    """Defined on first use, so importing this module needs no torch."""
    import torch
    from torch_sim.models.interface import ModelInterface
    from torch_sim.neighbors import torchsim_nl

    class _Prophet(ModelInterface):
        relax_batch_atoms = RELAX_BATCH_ATOMS
        singlepoint_batch_atoms = SINGLEPOINT_BATCH_ATOMS

        def __init__(self, network, config: dict, device):
            super().__init__()
            self._device = device
            self._dtype = torch.float32
            self._compute_stress = True
            self._compute_forces = True
            self._memory_scales_with = "n_atoms_x_density"
            self.network = network.to(device).eval()
            self.cutoff = float(max(config["cutoffs"]))
            # Atomic number -> the network's species index; -1 where the
            # model has no embedding for the element.
            numbers = sorted(int(z) for z in config["atomic_numbers"])
            lookup = torch.full((max(numbers) + 1,), -1, dtype=torch.long)
            for index, z in enumerate(numbers):
                lookup[z] = index
            self.register_buffer("species_index", lookup.to(device), persistent=False)

        def forward(self, state, **kwargs):
            positions = state.positions.detach().to(self._dtype)
            row_cell = state.row_vector_cell.detach().to(self._dtype)
            system_idx = state.system_idx
            n_systems = row_cell.shape[0]
            numbers = state.atomic_numbers
            if int(numbers.max()) >= len(self.species_index):
                raise ValueError("Prophet has no parameters for an element in this structure")
            species = self.species_index[numbers]
            if bool((species < 0).any()):
                raise ValueError("Prophet has no parameters for an element in this structure")

            pbc = state.pbc
            if not isinstance(pbc, torch.Tensor):
                pbc = torch.tensor([bool(pbc)] * 3, device=positions.device)
            pbc = pbc.to(positions.device)
            if pbc.ndim == 1:
                pbc = pbc.unsqueeze(0).expand(n_systems, -1)
            mapping, _, shifts = torchsim_nl(
                positions=positions,
                cell=row_cell,
                pbc=pbc,
                cutoff=self.cutoff,
                system_idx=system_idx,
            )
            edge_index = torch.stack([mapping[1], mapping[0]]).long()
            n_node = torch.bincount(system_idx, minlength=n_systems)
            n_edge = torch.bincount(system_idx[mapping[0]], minlength=n_systems)

            # The network takes gradients with respect to positions and strain.
            with torch.enable_grad():
                node_energies, forces, stress = self.network(
                    species,
                    positions.clone(),
                    shifts.to(self._dtype),
                    edge_index,
                    row_cell,
                    n_node,
                    n_edge,
                    system_idx,
                )
            energy = torch.zeros(n_systems, dtype=node_energies.dtype, device=positions.device)
            energy = energy.index_add(0, system_idx, node_energies.detach())
            return {
                "energy": energy,
                "forces": forces.detach(),
                "stress": stress.detach(),
            }

    return _Prophet


def ProphetTorchSimModel(network, config: dict, device):
    """The torch-sim model around a loaded Prophet network (``load_model``)."""
    return _model_class()(network, config, device)
