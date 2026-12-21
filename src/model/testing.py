"""
@author: Dr. Ekenedirichukwu Obianom

HOW TO USE
-----------
This module tests a trained model - wmlr, tdlr or wm_tdlr.

There are two functions, because there are two kinds of user:

    test_from_files(...)    <- start here, the easy way
        Give it the trained regressor, the list of test files
        and the folder they are in. It loads each file,
        prepares it for the method, predicts the output
        leads, and works out the chosen metrics per lead
        for each patient.

    test_model(regressor, batches, ...)
        The testing loop on its own. It only works with NumPy
        arrays and does not read files. Each batch must come
        with a name, so the results table can say which
        patient each row belongs to.

IMPORTANT: use the same method, reform_mode, source_leads
and time_step the model was trained with. A tdlr model
expects 300 features, wm_tdlr 600, wmlr 6 - testing with
the wrong method will not match.

Both return a results table - one row per patient.
By default it holds your paper's pair, correlation and RMSE:
    file_name, corr_lead_6, ..., corr_lead_11,
               rmse_lead_6, ..., rmse_lead_11

Pass metrics='all' for every metric defined in analysis.py
(corr, rmse, mse, r2, error_std, mean_error, mae), or a
tuple naming just the ones you want, e.g.
metrics=('corr', 'rmse', 'mean_error'). The metric
definitions live in analysis.py; this file only calls them.

as a dictionary:
    'file_names' - list of patient file names, one per row
    'results'    - the numbers, one row per patient, grouped
                   by metric in the order requested, one column
                   per output lead within each metric
    'averages'   - mean of each results column (NaNs ignored)
    'headers'    - column names for results / averages

The full y_test and y_pred signals are not kept - only the
metrics. If you want to plot one patient's reconstruction,
predict that single patient in the main script.

Nothing is saved to disk here. Saving is the caller's choice.

sample code:
------------
    results = test_from_files(regressor, test_set, input_dir,
                              method='tdlr')
    print(results['headers'])
    print(results['averages'])
"""

# %% Load libraries
import warnings
from pathlib import Path

import numpy as np

from wave_masking.data_extraction import load_hdf5
from model.analysis import evaluate_lead
from model.training import prepare_patient


# %% Metrics available from analysis.py, in table order
ALL_METRICS = ('corr', 'rmse', 'mse', 'r2',
               'error_std', 'mean_error', 'mae')


def _check_metrics(metrics):
    """Turn metrics='all' / a tuple of names into a checked tuple."""
    if metrics == 'all':
        return ALL_METRICS
    metrics = tuple(metrics)
    unknown = [name for name in metrics if name not in ALL_METRICS]
    if unknown or not metrics:
        raise ValueError(
            f"metrics must be 'all' or names from {ALL_METRICS}, "
            f"got {metrics}")
    return metrics


# %% The testing loop on its own (arrays only, no files)
def test_model(regressor, batches, outputs=(6, 7, 9, 10, 11),
               metrics=('corr', 'rmse')):
    """
    Test a fitted regressor.

    regressor is the fitted model returned by training.
    It is only asked to predict here - testing does not
    change the model.

    batches is a function. Each time it is called, it yields
    (file_name, x_batch, y_batch) for ONE patient at a time,
    already prepared for the method. One patient at a time,
    because the metrics are worked out per patient.

    metrics - 'all', or a tuple of metric names from
              analysis.py. Default ('corr', 'rmse').

    Returns the results dictionary described at the top.
    """
    outputs = list(outputs)
    metrics = _check_metrics(metrics)
    output_names = [f"lead_{idx}" for idx in outputs]
    headers = [f"{metric}_{name}"
               for metric in metrics for name in output_names]

    file_names = []
    test_results = []

    for i, (file_name, x_test, y_test) in enumerate(batches()):
        y_pred = regressor.predict(x_test)

        per_lead = [evaluate_lead(y_test[:, j], y_pred[:, j])
                    for j in range(y_pred.shape[1])]
        row = [per_lead[j][metric]
               for metric in metrics
               for j in range(y_pred.shape[1])]

        file_names.append(file_name)
        test_results.append(row)
        print(f"Testing {i + 1} done.")

    if not test_results:
        raise ValueError("no test patients given - check the test set")

    results_arr = np.asarray(test_results, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        averages = np.nanmean(results_arr, axis=0)

    return {
        'file_names': file_names,
        'results': results_arr,
        'averages': averages,
        'headers': headers,
    }


# %% The easy way: give it files, it does the rest
def test_from_files(regressor, test_set, input_dir, method='wmlr',
                    reform_mode='sigmoid', source_leads=(0, 1, 8),
                    time_step=100, inputs=None,
                    outputs=(6, 7, 9, 10, 11),
                    metrics=('corr', 'rmse')):
    """
    Test the model directly from HDF5 files.

    regressor    - the fitted model from training
    test_set     - list of file names to test on
    input_dir    - folder the files are in
    method       - 'wmlr', 'tdlr' or 'wm_tdlr'; use the same
                   method the model was trained with
    reform_mode  - 'zero', 'sigmoid' or 'base' wave masking
                   (wmlr and wm_tdlr); same mode as training.
                   The original wm_tdlr work used 'zero'.
    source_leads - the 3 input leads, default (0, 1, 8) = I, II, V3
    time_step    - past samples the model sees (tdlr, wm_tdlr)
    inputs       - wmlr/wm_tdlr input columns; default is the
                   source leads plus the 3 padded leads (12, 13, 14)
    outputs      - columns the model reconstructs
                   (leads V1, V2, V4, V5, V6)
    metrics      - 'all', or a tuple of metric names from
                   analysis.py; default ('corr', 'rmse')

    Returns the results dictionary described at the top.
    """
    input_dir = Path(input_dir)
    source_leads = tuple(source_leads)
    if inputs is None:
        inputs = list(source_leads) + [12, 13, 14]
    inputs = list(inputs)
    outputs = list(outputs)

    # One patient at a time, prepared by the same function
    # training uses, so the two can never drift apart.
    def make_batches():
        for file_name in test_set:
            ecg = load_hdf5(input_dir / file_name)
            x, y = prepare_patient(ecg, method, reform_mode,
                                   source_leads, inputs,
                                   outputs, time_step)
            yield file_name, x, y

    return test_model(regressor, make_batches, outputs=outputs,
                      metrics=metrics)
