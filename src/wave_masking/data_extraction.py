# %% Load libraries
from pathlib import Path
import h5py
import numpy as np
import ecgdeli
from ecgdeli.core.filtering.ecg_baseline_removal import ecg_baseline_removal

# %% Function to load HDF5 file
def load_hdf5(file_path):
    """Load an HDF5 file and return its ECG as a NumPy array."""
    with h5py.File(file_path, "r") as f:
        ecg = np.asarray(f["ecg"])
    return ecg

# %% Function to extract baseline and FPT from ECG
def extract_baseline_fpt(ecg, fs=500, input_leads=(0, 1, 8)):
    """
    Take a 5000x12 ECG array.
    Returns {"ecg": isoline-corrected 5000x12,
             "baseline": 5000x3 for leads I, II, V3,
             "fpt": beats x 13, MATLAB layout}
    """
    ecg = np.asarray(ecg)
    if ecg.ndim != 2 or ecg.shape[1] != 12:
        raise ValueError(f"expected (samples, 12), got {ecg.shape}")

    leads = list(input_leads)

    ecg_isoline = ecgdeli.correct_isoline(ecg)

    _, baseline = ecg_baseline_removal(ecg_isoline[:, leads], fs, 1, 0.5)

    ann = ecgdeli.annotate(ecg_isoline[:, leads], fs)
    fpt = ann.consensus.to_matlab()

    return {"ecg": ecg_isoline, "baseline": baseline, "fpt": fpt}

# %% Main function in the case this script is run directly
def main():
    # this file lives in src/wave_masking/, so repo root is 2 levels up
    REPO_ROOT = Path(__file__).resolve().parents[2]
    data_dir = REPO_ROOT / "data" / "previous"

    files = sorted(data_dir.glob("*.h5"))
    print(len(files), "files in", data_dir)

    for file_path in files:
        ecg = load_hdf5(file_path)
        result = extract_baseline_fpt(ecg)
        print(file_path.name,
                "ecg", result["ecg"].shape,
                "baseline", result["baseline"].shape,
                "fpt", result["fpt"].shape)

# %% Run the main function if this script is executed directly
if __name__ == "__main__":
    main()