"""
@author: Dr. Ekenedirichukwu Obianom

HOW TO USE
-----------
This module tests a trained wave-masking model.

There are two functions, because there are two kinds of user:

    test_from_files(...)    <- start here, the easy way
        Give it the trained regressor, the list of test files
        and the folder they are in. It loads each file,
        extracts baseline and FPT, applies the wave masking,
        predicts the output leads, and works out the chosen
        metrics per lead for each patient.

    test_model(regressor, batches, ...)
        The testing loop on its own. It only works with NumPy
        arrays and does not read files. Use this if your data
        is not in HDF5 files, or you want to prepare the
        batches yourself. Each batch must come with a name,
        so the results table can say which patient each row
        belongs to.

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

Nothing is saved to disk here. Saving is the caller's choice,
e.g. in the main script:
    import csv
    with open(output_dir / f"Test_results_for_{reform_mode}.csv",
              'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['file_name'] + results['headers'])
        for name, row in zip(results['file_names'], results['results']):
            writer.writerow([name] + list(row))

sample code:
------------
    results = test_from_files(regressor, test_set, input_dir,
                              reform_mode='sigmoid')
    print(results['headers'])
    print(results['averages'])

    # every metric from analysis.py, same table shape:
    results = test_from_files(regressor, test_set, input_dir,
                              reform_mode='sigmoid', metrics='all')
"""

# %% Load libraries
import warnings
from pathlib import Path

import numpy as np

from wave_masking.data_extraction import filter_ecg, load_hdf5, extract_baseline_fpt
from wave_masking.signal_alter import reform_ecg
from model.analysis import evaluate_lead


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

    regressor is the fitted model returned by train_model or
    train_from_files. It is only asked to predict here -
    testing does not change the model.

    batches is a function. Each time it is called, it yields
    (file_name, x_batch, y_batch) for ONE patient at a time,
    already sliced to the input and output leads. One patient
    at a time, because the metrics are worked out per patient.

    metrics - 'all', or a tuple of metric names from
              analysis.py. Default ('corr', 'rmse'), your
              paper's pair, so the table stays as it was
              unless you ask for more.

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

        # Judge each output lead once, then lay the numbers out
        # metric by metric to match the headers.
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
    # A metric that is NaN for every patient (e.g. corr on a
    # flat lead) averages to NaN - that is the answer, not
    # an error, so do not warn about it.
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
def test_from_files(regressor, test_set, input_dir,
                    reform_mode='sigmoid', source_leads=(0, 1, 8),
                    inputs=None, outputs=(6, 7, 9, 10, 11),
                    metrics=('corr', 'rmse')):
    """
    Test the model directly from HDF5 files.

    regressor    - the fitted model from training
    test_set     - list of file names to test on
    input_dir    - folder the files are in
    reform_mode  - 'zero', 'sigmoid' or 'base' wave masking;
                   use the same mode the model was trained with
    source_leads - the 3 input leads, default (0, 1, 8) = I, II, V3
    inputs       - columns used as model inputs; default is the
                   source leads plus the 3 padded leads (12, 13, 14)
    outputs      - columns the model reconstructs
                   (leads V1, V2, V4, V5, V6)
    metrics      - 'all', or a tuple of metric names from
                   analysis.py; default ('corr', 'rmse')

    Returns the results dictionary described at the top.
    """
    input_dir = Path(input_dir)
    source_leads = list(source_leads)
    if inputs is None:
        inputs = source_leads + [12, 13, 14]
    inputs = list(inputs)
    outputs = list(outputs)

    # This inner function prepares one patient at a time.
    # "yield" hands the patient to test_model, then pauses
    # here until test_model asks for the next one.
    def make_batches():
        for file_name in test_set:
            ecg = load_hdf5(input_dir / file_name)
            filtered_ecg = filter_ecg(ecg)  # Filter the ECG signal before extracting baseline and FPT
            result = extract_baseline_fpt(filtered_ecg, input_leads=source_leads)
            masked = reform_ecg(result, reform_mode,
                                source_leads=source_leads)  # 5000 x 15
            yield file_name, masked[:, inputs], masked[:, outputs]

    return test_model(regressor, make_batches, outputs=outputs,
                      metrics=metrics)
