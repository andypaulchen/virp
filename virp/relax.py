from ase.filters import Filter, FrechetCellFilter
from ase.optimize.bfgs import BFGS
from ase.optimize.bfgslinesearch import BFGSLineSearch
from ase.optimize.fire import FIRE
from ase.optimize.lbfgs import LBFGS, LBFGSLineSearch
from ase.optimize.mdmin import MDMin
from ase.optimize.sciopt import SciPyFminBFGS, SciPyFminCG
from ase import Atoms #, units
from pymatgen.core.structure import Structure # Molecule
from pymatgen.io.ase import AseAtomsAdaptor
from ase.optimize.optimize import Optimizer
import torch


OPTIMIZERS = {
    "FIRE": FIRE,
    "BFGS": BFGS,
    "LBFGS": LBFGS,
    "LBFGSLineSearch": LBFGSLineSearch,
    "MDMin": MDMin,
    "SciPyFminCG": SciPyFminCG,
    "SciPyFminBFGS": SciPyFminBFGS,
    "BFGSLineSearch": BFGSLineSearch,
}

# Calculators that can also be run through ALCHEMI's batched GPU optimizers
# calc_name -> MACE checkpoint name (as understood by mace_mp); mace_model uses calc_paths
ALCHEMI_MACE_CHECKPOINTS = {
    "mace_large": "large",
    "mace_medium": "medium",
    "mace_small": "small",
    "mace_omat": "medium-omat-0",
    "mace_r2scan": "mace-matpes-r2scan-0",
}
ALCHEMI_CALCS = {"tensornet_matpes_pbe_v2", "chgnet", "mace_model", *ALCHEMI_MACE_CHECKPOINTS}
ALCHEMI_OPTIMIZERS = ("FIRE2", "LBFGS")
TENSORNET_V2_NAME = "TensorNet-PES-MatPES-PBE-2025.2"


def _make_alchemi_convergence(fmax: float, relax_cell: bool):
    """Convergence hook matching ASE (FrechetCellFilter) semantics.

    A structure is converged when the largest per-atom force norm is <= fmax and,
    if the cell is relaxed, the largest row norm of the cell force
    (stress * volume / n_atoms, as in ASE's filter) is <= fmax.
    """
    from nvalchemi.dynamics.base import ConvergenceHook

    class _AseLikeConvergence(ConvergenceHook):
        def __init__(self):
            super().__init__(criteria=[
                {"key": "forces", "threshold": fmax, "reduce_op": "norm", "reduce_dims": -1}
            ])

        def evaluate_mask(self, batch):
            mask = super().evaluate_mask(batch)
            if relax_cell:
                n_atoms = torch.bincount(batch.batch_idx.long(), minlength=batch.num_graphs)
                volume = torch.linalg.det(batch.cell).abs()
                cell_force = batch.stress * (volume / n_atoms).view(-1, 1, 1)
                mask = mask & (cell_force.norm(dim=-1).amax(dim=-1) <= fmax)
            return mask

    return _AseLikeConvergence()


class ML_Relaxer:
    """ML_Relaxer is a class for structural relaxation."""
    
    def __init__(
        self,
        calc_name: str | str = "mace_large",
        calc_paths: str | None = None,
        optimizer: Optimizer | str = "FIRE",
        device: str | None = None,
        relax_cell: bool | None = True,
        ase_filter: Filter = FrechetCellFilter,
        batched: bool = False,
        batch_size: int = 64,
        batch_dtype: torch.dtype = torch.float32,
    ):
        """
        Args:
            calc_name (str): calculator name. Defaults to "mace_large".
                Options: chgnet, mace_large, mace_medium, mace_small, mace_model, m3gnet,
                mace_omat, mace_r2scan, tensornet_matpes_pbe_v2.
            calc_paths (str): path to the calculator (mace_model), or model name/path
                override (tensornet_matpes_pbe_v2). Defaults to None.
            optimizer (str or ase Optimizer): the optimization algorithm. Defaults to "FIRE".
            device (str): device to use. Defaults to "cuda".
            relax_cell (bool): whether to relax the lattice cell. Defaults to True.
            batched (bool): relax many structures at once on the GPU with NVIDIA ALCHEMI
                (see relax_batch). Supported for tensornet_matpes_pbe_v2, chgnet and the mace_* models.
                Defaults to False (one structure at a time with ASE).
            batch_size (int): max number of structures relaxed simultaneously when
                batched=True. Defaults to 64.
            batch_dtype (torch.dtype): floating point precision of the batched relaxation.
                float64 is only available for MACE models (the ASE path uses float64).
                Defaults to torch.float32.
        """
        # Adapt to CPU-only machines
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        if isinstance(optimizer, str):
            optimizer_obj = OPTIMIZERS.get(optimizer, None)
        elif optimizer is None:
            raise ValueError("Optimizer cannot be None")
        else:
            optimizer_obj = optimizer
        
        self.opt_class: Optimizer = optimizer_obj
        self.calc_name = calc_name
        self.ase_filter = ase_filter
        self.calc_paths = calc_paths
        self.ensemble = False # False unless using ensemble of cPaiNN models
        self.relax_cell = relax_cell
        self.batched = batched
        self.batch_size = batch_size
        self.batch_dtype = batch_dtype
        if batched and calc_name not in ALCHEMI_CALCS:
            raise ValueError(
                f"batched=True (ALCHEMI) is only supported for {sorted(ALCHEMI_CALCS)}, got '{calc_name}'"
            )
        self._alchemi_model = None
        self.calculator= self.get_calc()
    
    def predict(self, atoms: Atoms):
        """Predict the energy and forces of an Atoms object.
        
        Args:
            atoms (Atoms): the input Atoms object
        
        Returns:
            atoms (Atoms): the Atoms object with calculator set
        """
        atom_ml = atoms.copy()
        atom_ml.set_calculator(self.calculator)
        energy = atom_ml.get_potential_energy()
        forces = atom_ml.get_forces()
        return atom_ml

    def relax(
        self,
        atoms: Structure | Atoms,
        fmax: float = 0.1,
        steps: int = 500,
        traj_file: str | None = None,
        log_file: str = "opt.log",
        interval=1,
        verbose=False,
        **kwargs,
    ):
        """
        Relax an input Atoms.

        Args:
            atoms (Atoms): the atoms for relaxation
            fmax (float): total force tolerance for relaxation convergence. Defaults to 0.1.
            Here fmax is a sum of force and stress forces
            steps (int): max number of steps for relaxation. Defaults to 500.
            traj_file (str): the trajectory file for saving
            log_file (str): the log file for saving. Defaults to "opt.log"
            interval (int): the step interval for saving the trajectories. Defaults to 1.

            verbose (bool): Whether to have verbose output.
            kwargs: Kwargs pass-through to optimizer.
        """
        # Set the calculator
        if isinstance(atoms, Structure):
            atoms = atoms.to_ase_atoms()
        atoms.set_calculator(self.calculator)
        
        if self.relax_cell:
            atoms = self.ase_filter(atoms)
        optimizer = self.opt_class(atoms,trajectory=traj_file,logfile=log_file,**kwargs)
        optimizer.run(fmax=fmax, steps=steps)
        if isinstance(atoms, Filter):
            atoms = atoms.atoms

        # Save the final structure
        struct = AseAtomsAdaptor.get_structure(atoms)
        for key in struct.site_properties:
            struct.remove_site_property(property_name=key)

        if 'chgnet' in self.calc_name:
            struct.add_site_property(
            "magmom", [float(magmom) for magmom in atoms.get_magnetic_moments()]
        )

        return {
            "final_structure": struct
        }
    def _get_alchemi_model(self):
        """Load (once) the model wrapped for ALCHEMI dynamics, on self.device."""
        if self._alchemi_model is not None:
            return self._alchemi_model
        if self.calc_name == "tensornet_matpes_pbe_v2":
            if self.batch_dtype != torch.float32:
                raise ValueError("TensorNet only supports batch_dtype=torch.float32")
            import matgl
            from matgl.ext.alchmtk import TensorNetWrapper
            potential = matgl.load_model(self.calc_paths or TENSORNET_V2_NAME)
            model = TensorNetWrapper.from_potential(potential)
        elif self.calc_name == "chgnet":
            if self.batch_dtype != torch.float32:
                raise ValueError("CHGNet only supports batch_dtype=torch.float32")
            from chgnet.model import CHGNet
            from .alchemi_wrappers import CHGNetWrapper
            model = CHGNetWrapper(CHGNet.load(use_device=self.device))
        else:  # MACE
            from nvalchemi.models.mace import MACEWrapper
            checkpoint = self.calc_paths if self.calc_name == "mace_model" else ALCHEMI_MACE_CHECKPOINTS[self.calc_name]
            model = MACEWrapper.from_checkpoint(checkpoint, device=torch.device(self.device), dtype=self.batch_dtype)
        self._alchemi_model = model.to(self.device)
        return self._alchemi_model

    def relax_batch(
        self,
        structures: list[Structure],
        fmax: float = 0.1,
        steps: int = 500,
        batch_size: int | None = None,
        batch_optimizer: str = "FIRE2",
        verbose: bool = False,
    ):
        """Relax many structures in parallel on the GPU with NVIDIA ALCHEMI.

        Equivalent to calling relax() on every structure, but structures are
        grouped into batches (of at most batch_size) that are optimized together.
        Structures that converge early keep being stepped (harmlessly) until the
        whole batch converges or `steps` is reached.

        Args:
            structures (list[Structure]): input structures
            fmax (float): force (and, if relax_cell, cell-force) tolerance. Defaults to 0.1.
            steps (int): max number of optimizer steps per batch. Defaults to 500.
            batch_size (int): structures per batch. Defaults to self.batch_size.
            batch_optimizer (str): "FIRE2" or "LBFGS". Defaults to "FIRE2".
            verbose (bool): print per-batch progress.

        Returns:
            list[dict]: one per input structure, in order, with keys
            "final_structure" (Structure), "energy" (eV), "converged" (bool).
        """
        if self.calc_name not in ALCHEMI_CALCS:
            raise ValueError(f"relax_batch is not supported for '{self.calc_name}'")
        if batch_optimizer not in ALCHEMI_OPTIMIZERS:
            raise ValueError(f"batch_optimizer must be one of {ALCHEMI_OPTIMIZERS}")
        from nvalchemi.data import AtomicData, Batch
        from nvalchemi.dynamics import FIRE2, FIRE2VariableCell, LBFGS, LBFGSVariableCell
        from nvalchemi.dynamics.base import DynamicsStage
        from nvalchemi.dynamics.hooks import AlignCellHook
        from pymatgen.core.lattice import Lattice

        model = self._get_alchemi_model()
        # Some wrappers (MACE) only compute energy+forces by default; stress is needed for the cell.
        # matgl's TensorNetWrapper leaves batch.positions as a non-leaf clone unless stress is active
        # (it only restores them in its stress branch), which breaks the 2nd optimizer step. So keep
        # stress on for TensorNet even in fixed-cell mode.
        need_stress = self.relax_cell or self.calc_name == "tensornet_matpes_pbe_v2"
        model.model_config.active_outputs = {"energy", "forces"} | ({"stress"} if need_stress else set())
        batch_size = batch_size or self.batch_size
        results = []

        for start in range(0, len(structures), batch_size):
            chunk = structures[start:start + batch_size]
            data = []
            for s in chunk:
                d = AtomicData.from_structure(s, device=self.device, dtype=self.batch_dtype)
                n = len(s)
                d.forces = torch.zeros(n, 3, device=self.device, dtype=self.batch_dtype)
                d.energy = torch.zeros(1, 1, device=self.device, dtype=self.batch_dtype)
                d.add_node_property("velocities", torch.zeros(n, 3, device=self.device, dtype=self.batch_dtype))
                data.append(d)
            batch = Batch.from_data_list(data)

            convergence = _make_alchemi_convergence(fmax, bool(self.relax_cell))
            if batch_optimizer == "FIRE2":
                cls = FIRE2VariableCell if self.relax_cell else FIRE2
                opt = cls(model=model, dt=0.05, n_steps=steps, convergence_hook=convergence)
            else:
                cls = LBFGSVariableCell if self.relax_cell else LBFGS
                opt = cls(model=model, n_steps=steps, convergence_hook=convergence)
            for hook in model.make_neighbor_hooks():
                opt.register_hook(hook, stage=DynamicsStage.BEFORE_COMPUTE)
            if self.relax_cell:
                opt.register_hook(AlignCellHook(), stage=DynamicsStage.BEFORE_STEP)

            batch = opt.run(batch)

            # NB: evaluated on the forces/stress of the last positions/cell
            converged = convergence.evaluate_mask(batch).cpu().numpy()
            energies = batch.energy.view(-1).cpu().numpy()
            positions = batch.positions.detach().cpu().numpy()
            cells = batch.cell.detach().cpu().numpy().reshape(-1, 3, 3)
            counts = torch.bincount(batch.batch_idx.long(), minlength=batch.num_graphs).cpu().numpy()
            offsets = counts.cumsum() - counts
            for i, s in enumerate(chunk):
                sl = slice(offsets[i], offsets[i] + counts[i])
                struct = Structure(
                    Lattice(cells[i]) if self.relax_cell else s.lattice,
                    s.species,
                    positions[sl],
                    coords_are_cartesian=True,
                )
                results.append({
                    "final_structure": struct,
                    "energy": float(energies[i]),
                    "converged": bool(converged[i]),
                })
            if verbose:
                print(f"Relaxed {len(results)}/{len(structures)} structures "
                      f"({opt.step_count} steps, {int(converged.sum())}/{len(chunk)} converged in this batch)")
        return results

    def get_calc(self):
        """ Get calculator from the given name
        
        Args:
            calc_name (str): calculator name
            calc_paths (str): path to the calculator
            device (str): device to use
            
        Returns:
            calc (ase.calculators.calculator.Calculator): calculator object
        """
        if self.calc_name == 'chgnet':
            from chgnet.model.dynamics import CHGNetCalculator
            from chgnet.model import CHGNet
            print('Using CHGNet model')
            ensemble = False
            model = CHGNet.load()
            calc = CHGNetCalculator(model=model,use_device=self.device)
        elif self.calc_name == 'mace_large':
            from mace.calculators import mace_mp
            print('Using Mace-MP-0 large model')
            calc = mace_mp(model="large", dispersion=False, default_dtype="float64", device=self.device)
        elif self.calc_name == 'mace_medium':
            from mace.calculators import mace_mp
            print('Using Mace-MP-0 medium model')
            calc = mace_mp(model="medium", dispersion=False, default_dtype="float64", device=self.device)
        elif self.calc_name == 'mace_small':
            from mace.calculators import mace_mp
            print('Using Mace-MP-0 small model')
            calc = mace_mp(model="small", dispersion=False, default_dtype="float64", device=self.device)
        elif self.calc_name == 'mace_model':
            from mace.calculators import MACECalculator
            print('Using Mace personal model')
            calc =  MACECalculator(model_paths=self.calc_paths,device=self.device, default_dtype="float64")
        
        elif self.calc_name == 'm3gnet':
            from m3gnet.models import Potential, M3GNet, M3GNetCalculator
            potential = Potential(M3GNet.load())
            print('Using M3GNet model')
            calc = M3GNetCalculator(potential=potential, stress_weight=0.01)
        elif self.calc_name == 'mace_omat':
            from mace.calculators import mace_mp
            calc = mace_mp(model="medium-omat-0", dispersion=False, default_dtype="float64",device=self.device)
        elif self.calc_name == 'mace_r2scan':
            from mace.calculators import mace_mp
            calc = mace_mp(model="mace-matpes-r2scan-0", dispersion=False, default_dtype="float64",device=self.device)
        elif self.calc_name == 'tensornet_matpes_pbe_v2':
            # Requires a recent matgl (PyG backend, models hosted on the "materialyze" HF org).
            # calc_paths can override the pretrained model name or point to a local model dir.
            import matgl
            from matgl.ext.ase import PESCalculator
            model_name = self.calc_paths or "TensorNet-PES-MatPES-PBE-2025.2"
            print(f'Using TensorNet MatPES-PBE v2 model ({model_name})')
            potential = matgl.load_model(model_name)
            calc = PESCalculator(potential, stress_unit="eV/A3", use_voigt=True)
        else:
            raise RuntimeError('Calculator not found!')
        return calc
