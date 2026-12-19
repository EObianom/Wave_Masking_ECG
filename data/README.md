# Dataset Instructions

Raw ECG datasets are excluded from this repository via `.gitignore`.

## 1. CODE-15% Dataset (*Scientific Reports*, 2025)
1. Download the **CODE-15%** records and annotations from Zenodo: https://doi.org
2. Place the downloaded HDF5 (`.hdf5`) and metadata (`.csv`) files inside `data/raw/code15/`.
3. Run `python scripts/01_prepare_data.py` to filter the 10,000 normal 12-lead ECG records (10 s duration, resampled to 500 Hz).

## 2. PTB Diagnostic ECG Database (Optional / Pilot Comparison)
1. Download the **PTB Diagnostic ECG Database** from PhysioNet: https://physionet.org
2. Place the extracted patient folders inside `data/raw/ptb/`.
