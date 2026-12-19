"""
Converted from MATLAB to Python using xdandys/ecgdeli-py.

Assumes, as in the MATLAB original:
  - my_patients: a pandas DataFrame with patient_id, trace_file, exam_id columns
  - file_path:   pathlib.Path to the data folder
  - save_it_all(ecg, ecg_filtered_isoline, baseline, fpt, p_id, i, destination):
                 your Python version of the MATLAB helper

Install:  pip install "git+https://github.com/xdandys/ecgdeli-py" h5py scipy pandas
"""

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.signal import resample_poly

import ecgdeli
from ecgdeli.core.filtering.ecg_baseline_removal import ecg_baseline_removal

file_path = Path(__file__).resolve().parents[1] / "data"
my_patients = pd.read_csv(file_path / "no_disease" / "breakdown.csv")

# ---------------------------------------------------------------- main loop
Fs = 500               # target sampling rate (Hz)
input_leads = [0, 1, 8]  # MATLAB [1, 2, 9] = I, II, V3, 0-based in Python
failed_operation = []

for i, row in my_patients.iterrows():
    p_id = str(row["patient_id"])
    try:
        # Extract ECG
        loading = file_path / str(row["trace_file"])

        with h5py.File(loading, "r") as f:
            traces_ids = f["/exam_id"][:]
            # MATLAB h5read returns dimensions reversed; in h5py the
            # CODE-15% tracings dataset is (n_exams, 12 leads, 4096 samples)
            indice = int(np.where(traces_ids == row["exam_id"])[0][0])
            ecg = f["/tracings"][indice].T  # samples x leads

        T = 10             # time in secs
        original_fs = 400  # original sampling rate (Hz)

        ecg = ecg[48:4048, :]  # MATLAB 49:4048, remove padding -> 4000 samples

        # Resample 400 -> 500 Hz (MATLAB resample(x, Fs, originalFs))
        ecg_resampled = resample_poly(ecg, Fs, original_fs, axis=0)
        assert ecg_resampled.shape[0] == Fs * T

        # Filter it: ECG_High_Low_Filter(ecg, Fs, 1, 40)
        ecg_filtered = ecgdeli.bandpass_filter(ecg_resampled, Fs, low=1, high=40)
        # Notch_Filter(ecg, Fs, 60, 1)
        ecg_filtered = ecgdeli.notch_filter(ecg_filtered, Fs, freq=60, width=1)
        # Isoline_Correction(ecg)  (offset output dropped in the Python API)
        ecg_filtered_isoline = ecgdeli.correct_isoline(ecg_filtered)

        # Baseline for I, II, V3: [~, baseline] = ECG_Baseline_Removal(..., Fs, 1, 0.5)
        # The public remove_baseline() drops the baseline, so use the core
        # function, which returns (filtered, baseline) like MATLAB.
        _, baseline = ecg_baseline_removal(
            ecg_filtered_isoline[:, input_leads], Fs, 1, 0.5
        )

        # FPT for I, II, V3: Annotate_ECG_Multi(ecg, Fs)
        ann = ecgdeli.annotate(ecg_filtered_isoline[:, input_leads], Fs)
        # MATLAB FPT_MultiChannel table (1-based, same layout as MATLAB):
        fpt_multichannel = ann.consensus.to_matlab()
        # Python-native, 0-based, if save_it_all is rewritten for Python:
        # fpt_multichannel = ann.consensus

        last_char = p_id[-1]
        if last_char.isalpha() and last_char != "a":
            destination = file_path / "no_disease" / "others"
        else:
            destination = file_path / "no_disease" / "original"
        destination.mkdir(parents=True, exist_ok=True)
        save_it_all(ecg, ecg_filtered_isoline, baseline,
                    fpt_multichannel, p_id, i, destination)

    except Exception as e:
        print(f"Warning Occurred ({p_id}): {e}")
        failed_operation.append(p_id)

my_patients.to_csv(file_path / "no_disease" / "breakdown.csv", index=False)
pd.Series(failed_operation).to_csv(
    file_path / "no_disease" / "failed.csv", index=False, header=False
)
