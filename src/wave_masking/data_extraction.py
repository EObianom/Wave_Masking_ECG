"""
@author: Dr. Ekenedirichukwu Obianom

HOW TO USE
-----------
This module loads 12-lead ECG records from HDF5 files and extracts
the baseline and fiducial points (FPT) needed for wave masking.
How the HDF5 file should be saved:
    - one dataset named "ecg"
    - shape (5000, 12): 5000 samples, 12 leads
    - lead order I, II, III, aVR, aVL, aVF, V1-V6
    - sampled at 500 Hz, values in mV
    - longer signals are trimmed to 5000 with a warning,
        shorter signals raise an error

Functions:
    load_hdf5(file_path)
        Load an HDF5 file and return its ECG as a NumPy array
        (5000 samples x 12 leads). The file must contain a
        dataset named "ecg".

    filter_ecg(ecg, fs=500, low=1, high=40, notch_freq=60, notch_width=1)
        Filter a raw (samples x 12) ECG: bandpass 1-40 Hz, then
        60 Hz notch, as in the original MATLAB pipeline.
        Only use on raw signals - the demo files in data/previous
        are already filtered, filtering them again double-filters.

    extract_baseline_fpt(ecg, fs=500, input_leads=(0, 1, 8))
        Isoline-correct the ECG, then extract baseline and FPT
        for leads I, II, V3 (columns 0, 1, 8).
        Returns a dictionary:
            "ecg"      - isoline-corrected ECG (5000 x 12)
            "baseline" - baseline for I, II, V3 (5000 x 3)
            "fpt"      - fiducial points (beats x 13), MATLAB layout:
                column 0: P onset     column 7: QRS offset
                column 2: P offset    column 9: T onset
                column 3: QRS onset   column 11: T offset

sample code:
------------
    ecg = load_hdf5("data/previous/84.h5")
    result = extract_baseline_fpt(ecg)

    # for a raw, unfiltered signal, filter first:
    # ecg = filter_ecg(ecg)
    # result = extract_baseline_fpt(ecg)

    # then hand over to signal_alter.Reform, slicing the input leads:
    # template = Reform(ECG=result["ecg"][:, [0, 1, 8]],
    #                   FPT=result["fpt"], baseline=result["baseline"])

Running this file directly processes every .h5 file in
data/previous and prints the shape of each output.
"""

# %% Load libraries
from pathlib import Path
import h5py
import numpy as np
import ecgdeli
from ecgdeli.core.filtering.ecg_baseline_removal import ecg_baseline_removal

# %% Function to load HDF5 file
def load_hdf5(file_path):
    """
    Load an HDF5 file and return its ECG as a NumPy array (5000 x 12).

    The file must be saved with a single dataset named "ecg",
    shape (samples, 12), one column per lead in the order
    I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6,
    sampled at 500 Hz (5000 samples = 10 seconds).

    Raises ValueError if the file is not saved this way.
    If the signal is longer than 5000 samples, it is trimmed
    to the first 5000 and a warning is printed.
    """
    file_path = Path(file_path)
    if not file_path.is_file():
        raise FileNotFoundError(f"No such file: {file_path}")

    with h5py.File(file_path, "r") as f:
        if "ecg" not in f:
            raise ValueError(
                f"{file_path.name}: no dataset named 'ecg', "
                f"found {list(f.keys())}"
            )
        ecg = np.asarray(f["ecg"])

    if ecg.ndim != 2 or ecg.shape[1] != 12:
        raise ValueError(
            f"{file_path.name}: expected shape (samples, 12), got {ecg.shape}"
        )
    if ecg.shape[0] < 5000:
        raise ValueError(
            f"{file_path.name}: signal too short, {ecg.shape[0]} samples, "
            f"need at least 5000 (10 seconds at 500 Hz)"
        )
    if ecg.shape[0] > 5000:
        print(f"Warning: {file_path.name} has {ecg.shape[0]} samples, "
              f"trimmed to first 5000")
        ecg = ecg[:5000, :]

    return ecg

# %% Function to filter ECG
def filter_ecg(ecg, fs=500, low=1, high=40, notch_freq=60, notch_width=1):
    """
    Filter a (samples, 12) ECG the way the legacy MATLAB pipeline did:
    ECG_High_Low_Filter(ecg, Fs, 1, 40) then Notch_Filter(ecg, Fs, 60, 1).
    Returns the filtered ECG, same shape.
    """
    ecg = np.asarray(ecg)
    if ecg.ndim != 2 or ecg.shape[1] != 12:
        raise ValueError(f"expected (samples, 12), got {ecg.shape}")

    filtered = ecgdeli.bandpass_filter(ecg, fs, low=low, high=high)
    filtered = ecgdeli.notch_filter(filtered, fs, freq=notch_freq, width=notch_width)
    return filtered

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
        ecg_filtered = filter_ecg(ecg)
        result = extract_baseline_fpt(ecg_filtered)
        print(file_path.name,
                "ecg", result["ecg"].shape,
                "baseline", result["baseline"].shape,
                "fpt", result["fpt"].shape)

# %% Run the main function if this script is executed directly
if __name__ == "__main__":
    main()