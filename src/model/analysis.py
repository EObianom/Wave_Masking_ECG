"""
@author: Dr. Ekenedirichukwu Obianom

HOW TO USE
-----------
This module holds the metrics used to judge how well the
reconstructed ECG matches the true ECG. Each function takes
the true signal (y_test) and the predicted signal (y_pred)
for one lead of one patient, and returns one number.

Metrics:
    correlation(y_test, y_pred)
        Pearson correlation. 1 = perfect match of shape,
        0 = no relationship. NaN if either signal is flat,
        because correlation is not defined for a flat line.

    rmse(y_test, y_pred)
        Root mean square error, in mV. 0 = perfect.
        ECG signals are around 1 mV, so 0.1 mV RMSE means
        the prediction is off by about a tenth of the
        signal size on average.

    mse(y_test, y_pred)
        Mean square error, in mV^2. The square of RMSE.
        Reported because many papers use it, but RMSE is
        easier to read because it is in mV like the signal.

    r2(y_test, y_pred)
        R-squared (coefficient of determination).
        1 = perfect, 0 = no better than predicting the mean
        of the true signal, negative = worse than the mean.
        NaN if the true signal is flat.

    error_std(y_test, y_pred)
        Standard deviation of the error (y_test - y_pred),
        in mV. How much the error spreads around its mean.
        Small means the error is consistent; read it with
        mean_error to see if there is also an offset.

    mean_error(y_test, y_pred)
        Mean of (y_test - y_pred), in mV. Also called bias.
        0 = no systematic offset. Positive means the
        prediction sits below the true signal on average.

    mae(y_test, y_pred)
        Mean absolute error, in mV. Like RMSE but using
        absolute values, so a few large errors (e.g. at
        the R peak) pull it less than they pull RMSE.

    evaluate_lead(y_test, y_pred)
        All metrics for one lead, as a dictionary.

sample code:
------------
    from wave_masking.model.analysis import correlation, rmse

    r = correlation(y_test[:, 0], y_pred[:, 0])
    e = rmse(y_test[:, 0], y_pred[:, 0])
"""

# %% Load libraries
import numpy as np


# %% Metrics
def correlation(y_test, y_pred):
    """Pearson correlation for one lead. NaN if either is flat."""
    if np.std(y_test) == 0 or np.std(y_pred) == 0:
        return np.nan
    return float(np.corrcoef(y_test, y_pred)[0, 1])


def rmse(y_test, y_pred):
    """Root mean square error for one lead, in mV."""
    return float(np.sqrt(np.mean((y_test - y_pred) ** 2)))


def mse(y_test, y_pred):
    """Mean square error for one lead, in mV^2."""
    return float(np.mean((y_test - y_pred) ** 2))


def r2(y_test, y_pred):
    """R-squared for one lead. NaN if the true signal is flat."""
    ss_total = np.sum((y_test - np.mean(y_test)) ** 2)
    if ss_total == 0:
        return np.nan
    ss_residual = np.sum((y_test - y_pred) ** 2)
    return float(1 - ss_residual / ss_total)


def error_std(y_test, y_pred):
    """Standard deviation of the error for one lead, in mV."""
    return float(np.std(y_test - y_pred))


def mean_error(y_test, y_pred):
    """Mean error (bias) for one lead, in mV."""
    return float(np.mean(y_test - y_pred))


def mae(y_test, y_pred):
    """Mean absolute error for one lead, in mV."""
    return float(np.mean(np.abs(y_test - y_pred)))


def evaluate_lead(y_test, y_pred):
    """All metrics for one lead, as a dictionary."""
    return {
        'corr': correlation(y_test, y_pred),
        'rmse': rmse(y_test, y_pred),
        'mse': mse(y_test, y_pred),
        'r2': r2(y_test, y_pred),
        'error_std': error_std(y_test, y_pred),
        'mean_error': mean_error(y_test, y_pred),
        'mae': mae(y_test, y_pred),
    }
