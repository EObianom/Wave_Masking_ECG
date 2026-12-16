# Wave Masking for Electrocardiogram (ECG) Reconstruction

Official Python implementation of the **Wave Masking (WM)** preprocessing and linear regression framework for 12-lead ECG reconstruction, accompanying the following publications:

1. **Journal Paper (*Scientific Reports*, 2025):**  
   Obianom, E. N., Qaqos, N., Abdullahi, S. I., Ng, G. A., & Li, X. (2025). *Wave masking enhances electrocardiogram reconstruction with linear regression*. Scientific Reports, 15, 43158. https://doi.org/10.1038/s41598-025-27196-2

2. **Conference Paper (*Computing in Cardiology*, 2025):**  
   Obianom, E. N., Qaqos, N., Jasim, A. M., Abdullahi, S. I., Feng, F., Ng, G. A., & Li, X. (2025). *Wave Masking: Effect of Padding Techniques on the Reconstruction of Electrocardiogram*. Computing in Cardiology (CinC 2025), 52. https://doi.org/10.22489/CinC.2025.145

*(Foundational pilot work on the PTB database also appeared in Computing in Cardiology 2024: "The Potential of Wave Masking in 12-Lead Electrocardiogram Reconstruction".)*

---

## Overview
This repository provides the preprocessing, wavelet delineation, wave masking, and linear regression reconstruction pipeline for synthesizing missing precordial leads (V1, V2, V4, V5, V6) from reduced lead sets (Leads I, II, V3):
* **Signal Preprocessing:** Trimming to 10 s segments, resampling to 500 Hz, and denoising.
* **Wave Delineation:** Automated P-wave, QRS-complex, and T-wave boundary detection using [`ecgdeli`](https://github.com).
* **Wave Masking & Padding Schemes:** Zero-padding (**WMZ**), baseline-padding (**WMB**), sigmoid-padding (**WMS**), and temporal dependency (**WM_TD**) extensions.
* **Linear Regression Reconstruction:** Low-computation linear modeling evaluated via Pearson correlation (*r*) and Root Mean Square Error (RMSE).

## Installation
1. Clone this repository:
   ```bash
   git clone https://github.com<your-username>/wave-masking-ecg.git
   cd wave-masking-ecg
   ```
2. Create a Python environment (`>=3.10`) and install the package and dependencies:
   ```bash
   pip install -e .
   ```

## Dataset Setup
See [`data/README.md`](data/README.md) for instructions on downloading and placing the **CODE-15%** (or **PTB**) ECG records locally.

## Reproducing the Pipeline
Run the pipeline scripts sequentially from the repository root:
```bash
python scripts/01_prepare_data.py
python scripts/02_extract_masks.py
python scripts/03_evaluate.py
```

## Citation
If you use this code or the wave masking methodology in your research, please cite:

```bibtex
@article{obianom2025wavemasking,
  title={Wave masking enhances electrocardiogram reconstruction with linear regression},
  author={Obianom, Ekenedirichukwu N. and Qaqos, Noor and Abdullahi, Shamsu Idris and Ng, G. Andr{\'e} and Li, Xin},
  journal={Scientific Reports},
  volume={15},
  number={1},
  pages={43158},
  year={2025},
  doi={10.1038/s41598-025-27196-2}
}

@inproceedings{obianom2025padding,
  title={Wave Masking: Effect of Padding Techniques on the Reconstruction of Electrocardiogram},
  author={Obianom, Ekenedirichukwu N. and Qaqos, Noor and Jasim, Abdulhamed M. and Abdullahi, Shamsu Idris and Feng, Fan and Ng, G. Andr{\'e} and Li, Xin},
  booktitle={2025 Computing in Cardiology (CinC)},
  volume={52},
  year={2025},
  doi={10.22489/CinC.2025.145}
}
```

### Third-Party Software Attribution
Wave delineation in this repository relies on the Python port [`xdandys/ecgdeli-py`]([https://github.com/xdandys/ecgdeli-py]) (`v1.0.0`), which implements the original MATLAB toolbox:
> Pilia, N., Nagel, C., Lenis, G., Becker, S., Dössel, O., & Loewe, A. (2021). ECGdeli - An open source ECG delineation toolbox for MATLAB. *SoftwareX*, 13, 100639.

## License
This repository is maintained by **Ekenedirichukwu N. Obianom** and licensed under the **GNU General Public License v3.0 (GPL-3.0)**—see the [LICENSE](LICENSE) file for details.
