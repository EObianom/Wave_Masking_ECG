# Data

This repository does not contain the full CODE-15% dataset. It contains
two exam lists and a small demo sample, so the code can be tried without
downloading several gigabytes.

## Demo sample: `data/sample/`

50 patients, one file per patient, named by `exam_id` (for example
`1602069.h5`). Each file holds a single dataset named `ecg`:

- shape 5000 x 12 (10 seconds, 12 leads)
- lead order I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6
- sampled at 500 Hz, values in mV
- **raw signals, not filtered** — `prepare_patient` filters before
  masking, so do not filter them again by hand

The 50 exams are listed in `data/sample_exams.csv` (`exam_id`,
`trace_file`). They were chosen from patients outside the 10,000 used
for training, so the demo patients were never trained on.

## Full dataset: CODE-15% on Zenodo

The full data are the CODE-15% records on Zenodo, record 4916206:
https://zenodo.org/records/4916206

Download `exams.csv` and the `exams_part0.hdf5` to `exams_part17.hdf5`
files, and keep them together in one folder outside this repository.
Point `zenodo_dir` in the training scripts at that folder.

`data/randomised_exams.csv` lists the 10,000 exams used in the paper
(`exam_id`, `trace_file`): normal ECGs with none of the six listed
conditions, in randomised order. `load_zenodo_exam` in
`src/wave_masking/data_extraction.py` reads one exam at a time from its
part file, trims the padding (samples 49:4048 in the original MATLAB)
and resamples 400 to 500 Hz, returning a raw 5000 x 12 array. Training
streams patients one batch at a time, so the full dataset is never
loaded into memory at once.

## Regenerating the demo sample

With the Zenodo files downloaded, run `scripts/extract_sample.py`. It
reads `data/sample_exams.csv`, extracts each exam, and writes
`data/sample/<exam_id>.h5` in the format above.
