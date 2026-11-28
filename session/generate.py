# Example: Generate a database entry from disordered cells (and optionally, relax them)

from virp import Session, ML_Relaxer
import warnings
import sys

# Redirect stdout to a file
sys.stdout = open("out_generate.log", "w")

with warnings.catch_warnings():
    warnings.simplefilter("ignore")

    # Initialize the ML_Relaxer
    #mlrelaxer = ML_Relaxer(calc_name="mace_omat", calc_paths=None, optimizer="LBFGSLineSearch", relax_cell=True)

    # Batched GPU relaxation of all virtual cells with TensorNet + NVIDIA ALCHEMI
    # (needs matgl[alchmtk], i.e. nvalchemi-toolkit; see virp/relax.py)
    #mlrelaxer = ML_Relaxer(calc_name="tensornet_matpes_pbe_v2", relax_cell=True, batched=True, batch_size=64)
    #Session(relaxer=mlrelaxer)

    # Default Settings
    Session()

    # Custom Settings (for testing)
    #Session(folder_path = "", min_length=15.0, max_atoms=1000, length_floor=3.0, sample_size=400, relaxer = None)