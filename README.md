# Wave Masking for Electrocardiogram (ECG) Reconstruction
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25537711.svg)](https://doi.org/10.5281/zenodo.25537711)

Python implementation of wave masking and linear regression for
reconstructing missing precordial ECG leads. From leads **I, II and V3**
it reconstructs **V1, V2, V4, V5 and V6**.
<img width="1190" height="361" alt="output" src="https://github.com/user-attachments/assets/c7969d09-8d22-4961-b72f-4f23e9d7b094" />

What to cite depends on what you use — the trained models, the
code, or the dataset. See [How to cite](#how-to-cite) below.

## The three methods

All three use the same preparation, training and testing code. They
differ only in what the linear model is given as input:

| Method | Input to the model | Features |
|---|---|---|
| `wmlr` | Leads I, II, V3 plus their wave-masked (padded) versions | 6 |
| `tdlr` | The previous 100 samples of leads I, II, V3 | 300 |
| `wm_tdlr` | The previous 100 samples of all 6 channels above | 600 |

For `wmlr` and `wm_tdlr`, `reform_mode` chooses how the masked wave
segments are padded: `'zero'`, `'sigmoid'` or `'base'` (baseline).
The original work used `'sigmoid'` for `wmlr` and `'zero'` for
`wm_tdlr`. `tdlr` does not use `reform_mode`.

It would be important to note that the original research found that tdlr and
wm_tdlr do not perform significantly better than wmlr statistically. However, wmlr shows a
better visual reconstruction. That said, all methods have been reproduced in this repository
for research and analysis purposes and can be used as pleased within the license constraints.

## Installation

You need Python 3.11 or newer.

```bash
git clone https://github.com/EObianom/Wave_Masking_ECG.git
cd Wave_Masking_ECG
pip install -e .
```

## Quick start: the demo sample

`data/sample/` contains 50 patients, one `.h5` file per patient, separate from but extracted
similarly to the 10,000 patients used for training. They are there so you
can try the code without downloading the full dataset.

Open `scripts/train_test_lr.py`. The variables at the top are the only
things you need to change:

- `method` — `'wmlr'`, `'tdlr'` or `'wm_tdlr'`
- `reform_mode` — `'zero'`, `'sigmoid'` or `'base'`
- `input_dir` — defaults to `data/sample`

Then run it:

```bash
python scripts/train_test_lr.py
```

The files are shuffled with a fixed seed and split 80/20, so every
method is compared on the same patients. It prints the average
correlation and RMSE per reconstructed lead, saves the coefficients to
`outputs/model_coefficients_for_<method>_<reform_mode>.npz`, saves
per-patient results to `outputs/Test_results_for_<method>_<reform_mode>.xlsx`
(a `per_patient` sheet and an `averages` sheet), and plots one
reconstruction.

With only 50 demo patients the split is 40 train / 10 test, so treat
the numbers as a smoke test, not a result.

## Using your own ECG files

Save one file per patient, in HDF5 format, like this:

- one dataset named `ecg`
- shape `(5000, 12)` — 5000 samples, 12 leads
- lead order: I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6
- sampled at 500 Hz (10 seconds), values in mV
- **raw, unfiltered signals** — the code filters (1–40 Hz bandpass,
  then 60 Hz notch) before masking, so do not filter them yourself
- file names must **start with a number**, for example `001.h5` or
  `1602069.h5`, because the scripts sort files by that number

Signals longer than 5000 samples are trimmed to the first 5000 with a
warning. Shorter signals raise an error.

Saving a file from Python:

```python
import h5py
import numpy as np

# ecg is a (5000, 12) NumPy array, raw, in mV, leads in the order above
with h5py.File("001.h5", "w") as f:
    dataset = f.create_dataset(
        "ecg", data=ecg.astype(np.float32), compression="gzip"
    )
    dataset.attrs["sampling_rate_hz"] = 500
    dataset.attrs["units"] = "mV"
    dataset.attrs["leads"] = "I,II,III,aVR,aVL,aVF,V1,V2,V3,V4,V5,V6"
```

Put your files in one folder, point `input_dir` in
`scripts/train_test_lr.py` at that folder, choose `method` and
`reform_mode`, and run it as above.

## Testing a saved model without retraining

Open `scripts/test_lr.py` and set:

- `model_file` — the coefficients `.npz` to test. Models trained on
  all 10,000 patients are saved in `weights/`, named like
  `model_coefficients_for_wmlr_sigmoid_all_data.npz`. The method,
  `reform_mode` and `time_step` are read from inside the file, so the
  test always matches how the model was trained.
- `input_dir` — the folder holding your `.h5` files (defaults to
  `data/sample`)
- `test_start` / `test_finish` — which slice of the shuffled files to
  test on. The defaults (0.8 to 1.0) reproduce the held-out test set
  from `train_test_lr.py`. To test on **all** your files, set
  `test_start = 0.0` and `test_finish = 1.0`.

```bash
python scripts/test_lr.py
```

Results are saved to `outputs/` in the same Excel format as above.

## Training on the full CODE-15% dataset

The full data are the CODE-15% records on Zenodo, record 4916206:
https://zenodo.org/records/4916206

Download `exams.csv` and the `exams_part0.hdf5` to `exams_part17.hdf5`
files and keep them together in one folder **outside** this repository.
`data/randomised_exams.csv` lists the 10,000 exams used in the paper
(`exam_id`, `trace_file`): normal ECGs with none of the six listed
conditions, in randomised order. `data/sample_exams.csv` lists the 50
demo patients, chosen from patients outside those 10,000.

Open `scripts/train_large_lr.py`, point `zenodo_dir` at your Zenodo
folder, set `method` (`'wmlr'`, `'tdlr'` or `'wm_tdlr'`) and
`reform_mode` at the top, and run it:

```bash
python scripts/train_large_lr.py
```

It trains the one model you chose and saves it to `weights/` as
`model_coefficients_for_<method>_<reform_mode>_all_data.npz`, with its
training settings stored inside the file. Run it again with a
different `method` or `reform_mode` for each model you want.
Patients are streamed one batch at a time,
so the full dataset is never loaded into memory at once, but training
on 10,000 patients still takes a long time — expect hours for
`wmlr`, much less for `tdlr` and `wm_tdlr` at their default
settings, as explained below.

### Training settings and runtime

The three methods were not trained with identical settings in the
original work, and the defaults in `scripts/train_large_lr.py`
keep those original settings:

| Method  | Features | Batch size | Epochs | Iterations per batch |
|---------|----------|------------|--------|----------------------|
| wmlr    | 6        | 500        | 3      | 100                  |
| tdlr    | 300      | 10         | 2      | 1                    |
| wm_tdlr | 600      | 10         | 2      | 1                    |

"Iterations per batch" (`max_iter_per_batch`) is how many times
each batch is refitted before moving to the next batch. wmlr has
only 6 features, so 100 iterations per batch is affordable. tdlr
and wm_tdlr have 300 and 600 features; at 100 iterations per batch
they take roughly 50-100x longer to fit than wmlr (on my
machine, one all-data wmlr run took about 5 hours, while tdlr at
100 iterations per batch was on course for about 18 hours). The
original tdlr/wm_tdlr work used 1 iteration per batch, so that is
the default here.

All-data training times on the author's computer (
Intel Core Ultra 7 265H, 32 GB RAM, Windows; training is CPU-only,
the GPU is not used):

| Model              | Training time |
|--------------------|---------------|
| wmlr, sigmoid      | about 5 h 38 min |
| wmlr, zero         | about 5 h 38 min |
| wmlr, base         | about 6 h 30 min |
| tdlr               | about 18 min |
| wm_tdlr, zero      | about 44 min |

The base padding mode is slower because the baseline is extracted
and used for every section. Times will vary with hardware; the
relative ordering is the useful part for planning a run: wmlr
takes longest overall because of its 100 iterations per batch,
even though it has only 6 features.

Changing these settings changes the trained coefficients. If you
change them, your weights will differ from the published models
even on the same data. The settings used are saved inside each
`.npz` weights file (`epochs`, `batch_size`,
`max_iter_per_batch`), so a saved model always records how it was
trained.

Other differences from the original work to be aware of:

- Resampling from 400 Hz to 500 Hz uses
  `scipy.signal.resample_poly`, where the original MATLAB work
  used MATLAB's `resample`. The two are not numerically identical.
- Filtering and FPT annotation use the Python ecgdeli-py port
  where the original work used MATLAB ECGdeli.
- In wm_tdlr, `reform_mode` is a user choice. The original work
  used `'zero'`, since the 2025 conference paper found no
  significant difference between padding methods. wmlr defaults
  to `'sigmoid'`, as its padding shape more closely resembles
  the surrounding signal.

See [`data/README.md`](data/README.md) for more on the data files.

## Repository layout

```
src/wave_masking/   loading, filtering, baseline/FPT extraction,
                    wave masking, time-delay preparation, plotting
src/model/          training, testing and analysis (correlation, RMSE)
scripts/            train_test_lr.py, test_lr.py, train_large_lr.py
data/               demo sample and the exam lists
weights/            models trained on all 10,000 patients
outputs/            created when you run the scripts
```

## References

1. Obianom, E., Ng, G. A., & Li, X. Enhancing 12-Lead ECG
   Reconstruction with Comprehensive Component Parts as Input.
   *Journal of Electrocardiology*, vol. 85, pp. 18–19, 2024.

2. Obianom, E. N., Ng, G. A., & Li, X. The Potential of Wave Masking
   in 12-Lead Electrocardiogram Reconstruction.
   *Computing in Cardiology*, vol. 51, 2024.
   https://doi.org/10.22489/CinC.2024.188

3. Obianom, E. N., Qaqos, N., Abdullahi, S. I., Ng, G. A., & Li, X.
   Wave masking enhances electrocardiogram reconstruction with linear
   regression. *Scientific Reports* 15, 43158 (2025).
   https://doi.org/10.1038/s41598-025-27196-2

4. Obianom, E. N., Qaqos, N., Jasim, A. M., Abdullahi, S. I., Feng, F.,
   Ng, G. A., & Li, X. Wave Masking: Effect of Padding Techniques on
   the Reconstruction of Electrocardiogram.
   *Computing in Cardiology*, vol. 52, 2025.
   https://doi.org/10.22489/CinC.2025.145

Wave delineation uses
[`xdandys/ecgdeli-py`](https://github.com/xdandys/ecgdeli-py), the
Python port of the ECGdeli MATLAB toolbox:

> Pilia, N., Nagel, C., Lenis, G., Becker, S., Dössel, O., & Loewe, A.
> ECGdeli — An open source ECG delineation toolbox for MATLAB.
> *SoftwareX*, 13, 100639 (2021).

## How to cite

To cite this repository, you can use the "Cite this repository" button on
the repository page, which reads [`CITATION.cff`](CITATION.cff).

If you use this code or the trained models, please cite both the
Scientific Reports paper and the 2025 conference paper.

> Archived on Zenodo: https://doi.org/10.5281/zenodo.25537711

> Obianom, E. N., Qaqos, N., Abdullahi, S. I., Ng, G. A., & Li, X.
> Wave masking enhances electrocardiogram reconstruction with linear
> regression. *Scientific Reports* 15, 43158 (2025).
> https://doi.org/10.1038/s41598-025-27196-2

> Obianom, E. N., Qaqos, N., Jasim, A. M., Abdullahi, S. I.,
> Feng, F., Ng, G. A., & Li, X. Wave Masking: Effect of Padding
> Techniques on the Reconstruction of Electrocardiogram.
> *Computing in Cardiology*, vol. 52, 2025.
> https://doi.org/10.22489/CinC.2025.145

```bibtex
@article{obianom2025wavemasking,
  author  = {Obianom, Ekenedirichukwu N. and Qaqos, Noor and
             Abdullahi, Shamsu Idris and Ng, G. Andre and Li, Xin},
  title   = {Wave masking enhances electrocardiogram reconstruction
             with linear regression},
  journal = {Scientific Reports},
  volume  = {15},
  pages   = {43158},
  year    = {2025},
  doi     = {10.1038/s41598-025-27196-2}
}

@inproceedings{obianom2025padding,
  author    = {Obianom, Ekenedirichukwu N. and Qaqos, Noor and
               Jasim, A. M. and Abdullahi, Shamsu Idris and Feng, F. and
               Ng, G. Andre and Li, Xin},
  title     = {Wave Masking: Effect of Padding Techniques on the
               Reconstruction of Electrocardiogram},
  booktitle = {Computing in Cardiology},
  volume    = {52},
  year      = {2025},
  doi       = {10.22489/CinC.2025.145}
}
```

Please cite as follows, depending on what you use:

- **If you use the trained models**, also cite the dataset they
  were trained on. The data come from CODE-15%, hosted on Zenodo:

  > Ribeiro, A. H. et al. CODE-15%: a large scale annotated dataset
  > of 12-lead ECGs. Zenodo, 2021.
  > https://doi.org/10.5281/zenodo.4916206

- **If you use the code**, also cite ECGdeli. Wave delineation is 
  done by ecgdeli-py, the Python port of the
  ECGdeli MATLAB toolbox, available at
  https://github.com/xdandys/ecgdeli-py :

  > Pilia, N., Nagel, C., Lenis, G., Becker, S., Dössel, O., &
  > Loewe, A. ECGdeli — An open source ECG delineation toolbox for
  > MATLAB. *SoftwareX*, 13, 100639 (2021).

- **If you use the CODE-15% dataset itself**, cite Ribeiro et al.
  above, as its licence requires attribution.

## License

GNU General Public License v3.0 (GPL-3.0) — see [LICENSE](LICENSE).
