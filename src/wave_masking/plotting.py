"""
@author: Dr. Ekenedirichukwu Obianom

HOW TO USE
-----------
Optional plotting helpers for wave masking. The method does not
need this file - matplotlib does the plotting. These functions only
wrap the repeated, fiddly parts: the correct time axis at 500 Hz,
lead names in the order used everywhere else in this repo, and
shading the masked sections from the FPT columns signal_alter
actually uses (P onset 0, P offset 2, QRS onset 3, QRS offset 7,
T onset 9, T offset 11).

Functions:
    plot_ecg(ecg, fs=500, leads=None)
        Plot leads of a (samples x 12) ECG, one panel per lead.
        leads=None plots all 12; leads=[0, 1, 8] plots I, II, V3.

    plot_masked(ecg, masked, fpt, fs=500, lead=1, section="TP")
        Original vs masked signal for one lead, with the masked
        sections shaded. section is one of the signal_alter
        sections: "QRST", "PQRS", "TP", "T", "P", "QRS".
        ecg and masked are (samples x leads); lead is the column
        to show. If ecg is the 3-lead input (I, II, V3), lead=1
        is lead II.

    plot_reconstruction(y_test, y_pred, fs=500, lead=4, start=0, stop=None)
        Original vs predicted for one lead - the comparison
        everyone reproducing the paper wants to see. start/stop
        select a sample window, e.g. start=1100, stop=1600.

    plot_method_comparison(y_test, predictions, fs=500, lead=4,
                           start=1100, stop=1600)
        The paper figure: original vs predicted stacked with a
        vertical offset, one row per method. predictions is a
        dict like {"WMZ": y_pred_zero, "WMB": y_pred_base,
        "WMS": y_pred_sigmoid, "TD": y_pred_psclr,
        "WM_TD": y_pred_wmlr_psclr}, each (samples x leads).

Every function returns (fig, ax) - or (fig, axes) for plot_ecg -
and does not call plt.show(), so the caller decides whether to
show, save, or embed the figure.

sample code:
------------
    from wave_masking.plotting import plot_ecg, plot_masked

    fig, axes = plot_ecg(result["ecg"], leads=[0, 1, 8])
    fig, ax = plot_masked(result["ecg"][:, [0, 1, 8]], masked,
                          result["fpt"], lead=1, section="TP")
    plt.show()

Running this file directly plots a synthetic ECG as a smoke test.
"""

# %% Load libraries
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from wave_masking.data_extraction import extract_baseline_fpt, load_hdf5
from wave_masking.signal_alter import reform_ecg


LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF",
              "V1", "V2", "V3", "V4", "V5", "V6"]

# FPT columns as used in signal_alter.py
_P_START, _P_END = 0, 2
_Q_START, _Q_END = 3, 7
_T_START, _T_END = 9, 11


def _check_2d(name, signal):
    signal = np.asarray(signal, dtype=float)
    if signal.ndim == 1:
        signal = signal.reshape(-1, 1)
    if signal.ndim != 2:
        raise ValueError(f"{name}: expected (samples, leads), got {signal.shape}")
    return signal


def _masked_spans(fpt, section, n_samples):
    """(start, end) sample spans a section masks, mirroring signal_alter."""
    fpt = np.asarray(fpt)
    spans = []
    if section == "QRST":
        spans = [(r[_Q_START], r[_T_END]) for r in fpt]
    elif section == "PQRS":
        spans = [(r[_P_START], r[_Q_END]) for r in fpt]
    elif section == "QRS":
        spans = [(r[_Q_START], r[_Q_END]) for r in fpt]
    elif section == "P":
        spans = [(r[_P_START], r[_P_END]) for r in fpt]
    elif section == "T":
        spans = [(r[_T_START], r[_T_END]) for r in fpt]
    elif section == "TP":
        # remove_TP: first P, then T of one beat to P of the next,
        # then the last T
        spans = [(fpt[0, _P_START], fpt[0, _P_END])]
        spans += [(fpt[j - 1, _T_START], fpt[j, _P_END])
                  for j in range(1, len(fpt))]
        spans += [(fpt[-1, _T_START], fpt[-1, _T_END])]
    else:
        raise ValueError(
            f"Invalid section {section!r}, "
            "choose from 'QRST', 'PQRS', 'TP', 'T', 'P', 'QRS'")
    return [(max(0, int(s)), min(n_samples - 1, int(e)))
            for s, e in spans if e > 0 and s < n_samples]


# %% Plot ECG leads
def plot_ecg(ecg, fs=500, leads=None):
    """Plot leads of a (samples x 12) ECG. Returns (fig, axes)."""
    ecg = _check_2d("ecg", ecg)
    if leads is None:
        leads = list(range(ecg.shape[1]))
    time = np.arange(len(ecg)) / fs

    fig, axes = plt.subplots(len(leads), 1, sharex=True,
                             figsize=(12, 1.6 * len(leads)))
    axes = np.atleast_1d(axes)
    for ax, lead in zip(axes, leads):
        ax.plot(time, ecg[:, lead], linewidth=0.8)
        name = LEAD_NAMES[lead] if ecg.shape[1] == 12 else f"column {lead}"
        ax.set_ylabel(name, rotation=0, labelpad=25)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    return fig, axes


# %% Plot original vs masked, sections shaded
def plot_masked(ecg, masked, fpt, fs=500, lead=1, section="TP"):
    """Original vs masked for one lead, masked sections shaded."""
    ecg = _check_2d("ecg", ecg)
    masked = _check_2d("masked", masked)
    if ecg.shape != masked.shape:
        raise ValueError(f"ecg {ecg.shape} and masked {masked.shape} differ")
    time = np.arange(len(ecg)) / fs

    fig, ax = plt.subplots(figsize=(12, 3.5))
    for start, end in _masked_spans(fpt, section, len(ecg)):
        ax.axvspan(start / fs, end / fs, color="orange", alpha=0.25)
    ax.plot(time, ecg[:, lead], label="Original", linewidth=0.9)
    ax.plot(time, masked[:, lead], label=f"Masked ({section})", linewidth=0.9)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("mV")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig, ax


# %% Plot original vs predicted reconstruction
def plot_reconstruction(y_test, y_pred, fs=500, lead=4, start=0, stop=None):
    """Original vs predicted for one lead over a sample window."""
    y_test = _check_2d("y_test", y_test)
    y_pred = _check_2d("y_pred", y_pred)
    stop = len(y_test) if stop is None else stop
    time = np.arange(start, stop) / fs

    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.plot(time, y_test[start:stop, lead], label="Original", linewidth=1.2)
    ax.plot(time, y_pred[start:stop, lead], label="Predicted", linewidth=1.2)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("mV")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig, ax


# %% Paper figure: methods stacked with vertical offset
def plot_method_comparison(y_test, predictions, fs=500, lead=4,
                           start=1100, stop=1600, vertical_offset=2.0):
    """
    Original (blue) vs predicted (red) stacked per method, as in
    the original plotting script. predictions: {label: y_pred}.
    Returns (fig, ax).
    """
    y_test = _check_2d("y_test", y_test)
    time = np.arange(start, stop) / fs

    fig, ax = plt.subplots(figsize=(10, 2.2 * len(predictions)))
    for i, (label, y_pred) in enumerate(predictions.items()):
        y_pred = _check_2d(label, y_pred)
        offset = i * vertical_offset
        ax.plot(time, y_test[start:stop, lead] + offset,
                color="blue", linewidth=1.2)
        ax.plot(time, y_pred[start:stop, lead] + offset,
                color="red", linewidth=1.2)
        ax.text(time[-1] + 0.01, offset, label, va="center")
    ax.set_yticks([])
    ax.set_xlabel("Time (s)")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig, ax


# %% Main function in the case this script is run directly
def main():
    # Plot an ECG signal with masked sections.
    repo_root = Path(__file__).resolve().parents[2]
    file_path = repo_root / "data" / "previous" / "5500a.h5"

    ecg = load_hdf5(file_path)
    result = extract_baseline_fpt(ecg)
    masked = reform_ecg(result, reform_mode='sigmoid')
    fpt = result['fpt']

    plot_ecg(result['ecg'], leads=[0, 1, 8])
    plot_masked(result['ecg'][:, [0, 1, 8]], masked[:, 12:15],
                fpt, lead=0, section="QRST")
    plt.show()


# %% Run the main function if this script is executed directly
if __name__ == "__main__":
    main()
