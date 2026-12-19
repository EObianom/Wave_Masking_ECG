# %% Load libraries
from pathlib import Path
import h5py
import numpy as np

# %% Function to load HDF5 file
def load_hdf5(file_path):
    """Load an HDF5 file and return its ECG as a NumPy array."""
    with h5py.File(file_path, "r") as f:
        ecg = np.asarray(f["ecg"])
    return ecg

# %% Main function in the case this script is run directly
def main():
    # this file lives in src/wave_masking/, so repo root is 2 levels up
    REPO_ROOT = Path(__file__).resolve().parents[2]
    data_dir = REPO_ROOT / "data" / "previous"
    
    files = sorted(data_dir.glob("*.h5"))
    print(len(files), "files in", data_dir)

    for file_path in files:
        ecg = load_hdf5(file_path)
        print(file_path.name, ecg.shape)

# %% Run the main function if this script is executed directly
if __name__ == "__main__":
    main()