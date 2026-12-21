# %% Import libraries
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from wave_masking.data_extraction import load_hdf5, load_zenodo_exam


# %% Declare variables
REPO_ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
zenodo_dir = Path("D:/PhD Period/Database/code 15%")
sample_csv = REPO_ROOT / "data" / "sample_exams.csv"
sample_dir = REPO_ROOT / "data" / "sample"
sample_dir.mkdir(parents=True, exist_ok=True)

print("Zenodo folder:", zenodo_dir)
print("Sample list:  ", sample_csv)
print("Saving to:    ", sample_dir)


# %% Load the sample list and check it
exams = pd.read_csv(sample_csv)
print(len(exams), "sample exams")
print(exams.head())

# Stop early if the list is not what we expect
if list(exams.columns) != ['exam_id', 'trace_file']:
    raise ValueError(f"sample_exams.csv should have exam_id and "
                     f"trace_file columns, got {list(exams.columns)}")
if exams['exam_id'].duplicated().any():
    raise ValueError("sample_exams.csv has duplicate exam_ids")


# %% Extract one exam first and check it
# load_zenodo_exam already does the MATLAB steps: trim the
# padding (samples 49:4048) and resample 400 -> 500 Hz,
# returning a raw 5000 x 12 array.
first = exams.iloc[0]
ecg = load_zenodo_exam(zenodo_dir, first['trace_file'], first['exam_id'])
print("First exam", first['exam_id'], "shape", ecg.shape)


# %% Extract all sample exams and save them
# One file per patient, named exam_id.h5, holding a single
# dataset "ecg" - the exact format load_hdf5() reads.
# These are RAW signals (not filtered), unlike data/previous.
saved = 0
for _, row in exams.iterrows():
    ecg = load_zenodo_exam(zenodo_dir, row['trace_file'], row['exam_id'])

    if ecg.shape != (5000, 12):
        raise ValueError(f"exam_id {row['exam_id']}: expected "
                         f"(5000, 12), got {ecg.shape}")

    out_path = sample_dir / f"{row['exam_id']}.h5"
    with h5py.File(out_path, "w") as f:
        dataset = f.create_dataset("ecg", data=ecg.astype(np.float32),
                                   compression="gzip")
        dataset.attrs["sampling_rate_hz"] = 500
        dataset.attrs["units"] = "mV"
        dataset.attrs["leads"] = "I,II,III,aVR,aVL,aVF,V1,V2,V3,V4,V5,V6"
        dataset.attrs["source"] = "CODE-15% Zenodo record 4916206"
        dataset.attrs["exam_id"] = int(row['exam_id'])
        dataset.attrs["already_filtered"] = False

    saved += 1
    print(f"{saved}/{len(exams)} saved {out_path.name}")

print("Done.", saved, "files in", sample_dir)


# %% Check one saved file loads back correctly
check_file = sample_dir / f"{exams.iloc[0]['exam_id']}.h5"
ecg_check = load_hdf5(check_file)
print(check_file.name, "loads as", ecg_check.shape)

# %%