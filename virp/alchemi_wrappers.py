"""NVIDIA ALCHEMI (nvalchemi-toolkit) model wrappers for models without an official one.

MACE and TensorNet are wrapped by nvalchemi / matgl themselves (see ML_Relaxer._get_alchemi_model).
CHGNet is wrapped here.

CHGNet builds its own crystal graph (atom graph + bond graph with angles) on the CPU, so unlike
the other models it does not use ALCHEMI's GPU neighbor lists. Each model call therefore converts
the batch back to pymatgen structures, builds the CHGNet graphs on the CPU (cheap, ~7 ms per
structure) and runs ONE batched forward pass on the GPU. Forces and stress come from CHGNet's own
autograd (with create_graph=True, which makes the backward pass expensive).

In practice the per-structure cost of CHGNet's batched forward/backward (~70 ms for 64 atoms) is
not lower than the serial ASE calculator, so batching alone gives no speed-up with FIRE2. The gain
comes from the optimizer: batch_optimizer="LBFGS" needs far fewer steps (about 3x faster than ASE
in our tests). MACE and TensorNet, which use ALCHEMI's GPU neighbor lists, benefit much more.
"""

from __future__ import annotations

from typing import Any

import torch
from pymatgen.core.lattice import Lattice
from pymatgen.core.structure import Structure
from torch import nn

try:
    from nvalchemi.data import AtomicData, Batch
    from nvalchemi.models.base import BaseModelMixin, ModelConfig

    _NVALCHEMI_AVAILABLE = True
except ImportError:  # pragma: no cover
    _NVALCHEMI_AVAILABLE = False
    BaseModelMixin = object  # type: ignore[misc,assignment]

__all__ = ["CHGNetWrapper"]

GPA_TO_EV_PER_A3 = 1.0 / 160.21766208  # CHGNet returns stress in GPa


class CHGNetWrapper(nn.Module, BaseModelMixin):  # type: ignore[misc]
    """nvalchemi-toolkit wrapper for CHGNet (batched energy, forces, stress).

    Args:
        model (chgnet.model.CHGNet): a loaded CHGNet model (e.g. CHGNet.load()).
    """

    def __init__(self, model) -> None:
        if not _NVALCHEMI_AVAILABLE:
            raise ImportError(
                "nvalchemi-toolkit is required to use CHGNetWrapper. Install it with: pip install nvalchemi-toolkit"
            )
        super().__init__()
        self.model = model
        # Forces/stress are produced by CHGNet's own autograd, so nothing is declared as
        # autograd output of the wrapper, and no ALCHEMI neighbor list is requested.
        self.model_config = ModelConfig(
            outputs=frozenset({"energy", "forces", "stress"}),
            active_outputs={"energy", "forces", "stress"},
            autograd_outputs=frozenset(),
            autograd_inputs=frozenset(),
            required_inputs=frozenset(),
            optional_inputs=frozenset({"cell"}),
            supports_pbc=True,
            needs_pbc=False,
            neighbor_config=None,
        )

    # ------------------------------------------------------------------
    def embedding_shapes(self) -> dict[str, tuple[int, ...]]:
        dim = int(self.model.atom_fea_dim)
        return {"node_embeddings": (dim,), "graph_embeddings": (dim,)}

    def compute_embeddings(self, data, **kwargs: Any):
        raise NotImplementedError("CHGNetWrapper does not implement compute_embeddings")

    @property
    def _device(self) -> torch.device:
        return next(self.model.parameters()).device

    # ------------------------------------------------------------------
    def forward(self, data, **kwargs: Any):
        """Run CHGNet on a Batch and return energy [B, 1], forces [N, 3], stress [B, 3, 3] (eV/A^3)."""
        if isinstance(data, AtomicData):
            data = Batch.from_data_list([data])

        active = self.model_config.active_outputs & self.model_config.outputs
        task = "e" + ("f" if "forces" in active else "") + ("s" if "stress" in active else "")

        batch_idx = data.batch_idx.long()
        B = data.num_graphs
        counts = torch.bincount(batch_idx, minlength=B).cpu().numpy()
        offsets = counts.cumsum() - counts
        positions = data.positions.detach().double().cpu().numpy()
        numbers = data.atomic_numbers.detach().cpu().numpy()
        cells = data.cell.detach().double().cpu().numpy().reshape(-1, 3, 3)

        graphs = []
        for i in range(B):
            sl = slice(offsets[i], offsets[i] + counts[i])
            structure = Structure(
                Lattice(cells[i]), numbers[sl], positions[sl], coords_are_cartesian=True
            )
            graphs.append(self.model.graph_converter(structure).to(self._device))

        pred = self.model(graphs, task=task)

        dtype = data.positions.dtype
        n_atoms = torch.as_tensor(counts, device=self._device)
        energy = pred["e"].view(-1)
        if self.model.is_intensive:  # CHGNet returns energy per atom
            energy = energy * n_atoms
        result: dict[str, torch.Tensor] = {"energy": energy.detach().to(dtype).view(B, 1)}
        if "f" in pred:
            result["forces"] = torch.cat(pred["f"]).detach().to(dtype)
        if "s" in pred:
            result["stress"] = (torch.stack(pred["s"]) * GPA_TO_EV_PER_A3).detach().to(dtype)
        return self.adapt_output(result, data)

    def adapt_output(self, model_output: dict[str, Any], data):
        output = super().adapt_output(model_output, data)
        for key in ("energy", "forces", "stress"):
            if model_output.get(key) is not None:
                output[key] = model_output[key]
        return output
