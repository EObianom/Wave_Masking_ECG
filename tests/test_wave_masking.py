"""
@author: Dr. Ekenedirichukwu Obianom

Tests for the wave-masking repo.

Run from the repo root:
    python -m pytest tests/ -v

These tests use small synthetic signals, not real patient
data, so they run in seconds and need no downloads. They
check shapes, ordering and the maths - the things that
break silently if someone changes the code later.
"""

import numpy as np
import pytest

from wave_masking.data_extraction import load_hdf5
from wave_masking.signal_alter import reform_ecg, time_delay_ecg
from model.analysis import correlation, rmse, evaluate_lead
from model.training import prepare_patient, train_model, get_coefficients


# %% Helpers: small synthetic signals
def synthetic_ecg(samples=5000, seed=17):
    """A fake 12-lead ECG: smooth waves plus a little noise."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 10, samples)
    ecg = np.column_stack([
        np.sin(2 * np.pi * 1.2 * t + lead) for lead in range(12)
    ])
    return ecg + 0.01 * rng.standard_normal(ecg.shape)


def synthetic_result(samples=5000):
    """The dictionary extract_baseline_fpt returns, faked."""
    ecg = synthetic_ecg(samples)
    # Three fake beats, FPT columns in MATLAB layout
    fpt = np.array([
        [100, 130, 160, 200, 220, 240, 260, 300, 320, 400, 450, 500, 0],
        [1100, 1130, 1160, 1200, 1220, 1240, 1260, 1300, 1320, 1400, 1450, 1500, 0],
        [2100, 2130, 2160, 2200, 2220, 2240, 2260, 2300, 2320, 2400, 2450, 2500, 0],
    ], dtype=float)
    return {"ecg": ecg,
            "baseline": np.zeros((samples, 3)),
            "fpt": fpt}


# %% time_delay_ecg: shapes and ordering
def test_time_delay_shapes():
    ecg = synthetic_ecg()
    x, y = time_delay_ecg(ecg)
    assert x.shape == (4900, 300)   # 100 samples x 3 leads
    assert y.shape == (4900, 5)


def test_time_delay_any_number_of_leads():
    ecg = synthetic_ecg()
    x, _ = time_delay_ecg(ecg, input_leads=(0, 1))
    assert x.shape == (4900, 200)
    x, _ = time_delay_ecg(ecg, input_leads=(0, 1, 2, 8, 9))
    assert x.shape == (4900, 500)


def test_time_delay_ordering_matches_legacy():
    # Row 0 must be samples 0..99 of leads I, II, V3,
    # flattened sample by sample - the legacy ordering.
    # Coefficients trained with a different order are useless.
    ecg = np.arange(5000 * 12, dtype=float).reshape(5000, 12)
    x, y = time_delay_ecg(ecg)
    legacy_row = ecg[0:100][:, [0, 1, 8]].reshape(-1)
    assert np.allclose(x[0], legacy_row)
    assert np.allclose(y[0], ecg[100, [6, 7, 9, 10, 11]])


# %% reform_ecg: masked shape and modes
@pytest.mark.parametrize("mode", ["zero", "sigmoid", "base"])
def test_reform_ecg_shape(mode):
    masked = reform_ecg(synthetic_result(), mode)
    assert masked.shape == (5000, 15)   # 12 leads + 3 padded


def test_reform_ecg_bad_mode_raises():
    with pytest.raises(ValueError):
        reform_ecg(synthetic_result(), "not_a_mode")


# %% prepare_patient: the three methods
def test_prepare_patient_wmlr():
    x, y = prepare_patient(synthetic_ecg(), "wmlr", "sigmoid",
                           (0, 1, 8), [0, 1, 8, 12, 13, 14],
                           [6, 7, 9, 10, 11], 100)
    assert x.shape == (5000, 6)
    assert y.shape == (5000, 5)


def test_prepare_patient_tdlr():
    x, y = prepare_patient(synthetic_ecg(), "tdlr", "sigmoid",
                           (0, 1, 8), [0, 1, 8, 12, 13, 14],
                           [6, 7, 9, 10, 11], 100)
    assert x.shape == (4900, 300)
    assert y.shape == (4900, 5)


def test_prepare_patient_wm_tdlr():
    x, y = prepare_patient(synthetic_ecg(), "wm_tdlr", "zero",
                           (0, 1, 8), [0, 1, 8, 12, 13, 14],
                           [6, 7, 9, 10, 11], 100)
    assert x.shape == (4900, 600)   # 100 samples x 6 channels
    assert y.shape == (4900, 5)


def test_prepare_patient_bad_method_raises():
    with pytest.raises(ValueError):
        prepare_patient(synthetic_ecg(), "not_a_method", "sigmoid",
                        (0, 1, 8), [0, 1, 8, 12, 13, 14],
                        [6, 7, 9, 10, 11], 100)


# %% analysis: metrics on known answers
def test_perfect_prediction():
    y = synthetic_ecg()[:, 6]
    assert correlation(y, y) == pytest.approx(1.0)
    assert rmse(y, y) == pytest.approx(0.0)


def test_evaluate_lead_keys():
    y = synthetic_ecg()[:, 6]
    scores = evaluate_lead(y, y + 0.1)
    for key in ("corr", "rmse", "mse", "r2",
                "error_std", "mean_error", "mae"):
        assert key in scores
    assert scores["mse"] == pytest.approx(scores["rmse"] ** 2)
    assert scores["mean_error"] == pytest.approx(-0.1)


# %% training: the loop learns something simple
def test_train_model_learns_linear_relation():
    rng = np.random.default_rng(17)
    true_coefficients = rng.standard_normal((5, 6))

    def make_batches():
        for _ in range(4):
            x = rng.standard_normal((2000, 6))
            yield x, x @ true_coefficients.T

    regressor = train_model(make_batches, epochs=3,
                            max_iter_per_batch=5)
    coefficients, intercepts = get_coefficients(regressor)
    assert coefficients.shape == (5, 6)
    assert intercepts.shape == (5,)
    assert np.allclose(coefficients, true_coefficients, atol=0.1)


# %% load_hdf5: format checking
def test_load_hdf5_round_trip(tmp_path):
    import h5py
    ecg = synthetic_ecg()
    path = tmp_path / "12345.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("ecg", data=ecg)
    loaded = load_hdf5(path)
    assert loaded.shape == (5000, 12)
    assert np.allclose(loaded, ecg)


def test_load_hdf5_rejects_wrong_format(tmp_path):
    import h5py
    path = tmp_path / "bad.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("not_ecg", data=np.zeros((5000, 12)))
    with pytest.raises(ValueError):
        load_hdf5(path)


def test_load_hdf5_rejects_short_signal(tmp_path):
    import h5py
    path = tmp_path / "short.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("ecg", data=np.zeros((1000, 12)))
    with pytest.raises(ValueError):
        load_hdf5(path)
