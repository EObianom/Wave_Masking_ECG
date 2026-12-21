"""
@author: Dr. Ekenedirichukwu Obianom

HOW TO USE
-----------
This module trains the linear regression models.

There are three front doors, because there are three ways
the data can arrive, and one engine underneath:

    train_from_files(...)   <- saved .h5 files in a folder
    train_from_zenodo(...)  <- CODE-15% Zenodo part files,
                               listed in a csv of exam_ids
    train_model(make_batches, ...)
        The training loop on its own. It only works with
        NumPy arrays and does not read files.

    get_coefficients(regressor)
        Returns (coefficients, intercepts) from a fitted model.

    prepare_patient(ecg, method, ...)
        One patient's (x, y) rows for a method. testing.py
        uses this too, so training and testing always
        prepare patients exactly the same way.

Both front doors take method='wmlr', 'tdlr' or 'wm_tdlr':
    'wmlr'    - wave masking: inputs are leads I, II, V3
                plus the 3 padded leads (6 features)
    'tdlr'    - time delay: inputs are the previous
                time_step samples of leads I, II, V3,
                flattened (300 features by default)
    'wm_tdlr' - both: mask first, then window the history
                of all 6 input channels (600 features).
                reform_mode is the user's choice; the
                original work used 'zero'.
Data is read one batch at a time, so the whole dataset
is never held in memory. Note tdlr batches are much
bigger than wmlr batches - keep batch_size small there.

sample code:
------------
    regressor = train_from_files(train_set, input_dir,
                                 method='tdlr', batch_size=10)
    coefficients, intercepts = get_coefficients(regressor)
    y_pred = regressor.predict(x_test)
"""

# %% Load libraries
import numpy as np
import pandas as pd
from sklearn.linear_model import SGDRegressor
from sklearn.multioutput import MultiOutputRegressor

from wave_masking.data_extraction import (
    filter_ecg, load_hdf5, extract_baseline_fpt, load_zenodo_exam)
from wave_masking.signal_alter import reform_ecg, time_delay_ecg


# %% Prepare one patient according to the method
def prepare_patient(ecg, method, reform_mode, source_leads,
                     inputs, outputs, time_step):
    """
    Filter one patient's ECG and turn it into (x, y) rows.
    The three methods compose two steps:
        masking    - reform_ecg adds the 3 padded leads
        time delay - window the input channels' history
    wmlr:    mask only        x (5000, 6),   y (5000, 5)
    tdlr:    time delay only  x (4900, 300), y (4900, 5)
    wm_tdlr: mask, then delay x (4900, 600), y (4900, 5)
    """

    filtered_ecg = filter_ecg(ecg)

    if method == 'wmlr':
        result = extract_baseline_fpt(filtered_ecg, input_leads=source_leads)
        masked = reform_ecg(result, reform_mode,
                            source_leads=source_leads)  # 5000 x 15
        return masked[:, inputs], masked[:, outputs]

    elif method == 'tdlr':
        # Window the history of leads I, II, V3: 4900 x 300
        return time_delay_ecg(filtered_ecg, source_leads=source_leads,
                              outputs=outputs, time_step=time_step)

    elif method == 'wm_tdlr':
        # wm_tdlr: mask first, then window the history of all
        # 6 input channels (I, II, V3 and the padded leads):
        # 4900 x 600. time_delay_ecg takes column numbers, so
        # the masked 5000 x 15 goes straight in.
        result = extract_baseline_fpt(filtered_ecg, input_leads=source_leads)
        masked = reform_ecg(result, reform_mode,
                            source_leads=source_leads)      # 5000 x 15
        return time_delay_ecg(masked, source_leads=tuple(inputs),
                            outputs=tuple(outputs), time_step=time_step)

    else:
        raise ValueError(
                    f"Unknown method: {method!r} - use 'wmlr', 'tdlr' or 'wm_tdlr'")

# %% The training loop on its own (arrays only, no files)
def train_model(make_batches, epochs=2, max_iter_per_batch=1,
                eta0=0.01, seed=17):
    """
    Train a multi-output SGD regressor.

    make_batches is a function. Each time it is called, it
    yields (x_batch, y_batch) NumPy arrays, one batch at a
    time. It is called once per epoch, so the data is
    re-read each epoch instead of held in memory.

    Returns the fitted regressor.
    """
    reg = SGDRegressor(eta0=eta0, random_state=seed)
    regressor = MultiOutputRegressor(reg)

    for epoch in range(epochs):
        for i, (x_batch, y_batch) in enumerate(make_batches()):
            for j in range(max_iter_per_batch):
                regressor.partial_fit(x_batch, y_batch)
                print(f'Fitting iteration {j + 1}/{max_iter_per_batch} '
                      f'of batch {i + 1} of epoch {epoch + 1}/{epochs} done.')
            print(f"Epoch {epoch + 1}/{epochs}, batch {i + 1} done.")

    return regressor


# %% The easy way: give it files, it does the rest
def train_from_files(train_set, input_dir, method='wmlr',
                     reform_mode='sigmoid', source_leads=(0, 1, 8),
                     time_step=100, max_iter_per_batch=1,
                     batch_size=50, epochs=2, eta0=0.01, seed=17,
                     inputs=(0, 1, 8, 12, 13, 14),
                     outputs=(6, 7, 9, 10, 11)):
    """
    Train the model directly from HDF5 files.

    train_set   - list of file names to train on
    input_dir   - folder the files are in
    method      - 'wmlr', 'tdlr' or 'wm_tdlr' (both)
    reform_mode - 'zero', 'sigmoid' or 'base' (wmlr only)
    time_step   - past samples the model sees (tdlr only)
    inputs      - wmlr input columns (leads I, II, V3 and
                  the 3 padded leads); ignored for tdlr,
                  where inputs are built from source_leads
    outputs     - columns the model learns to reconstruct
                  (leads V1, V2, V4, V5, V6)

    Returns the fitted regressor.
    """
    inputs = list(inputs)
    outputs = list(outputs)

    # This inner function prepares one batch at a time.
    # "yield" hands the batch to train_model, then pauses
    # here until train_model asks for the next batch.
    # Only one batch exists in memory at any moment.
    def make_batches():
        for start in range(0, len(train_set), batch_size):
            batch_files = train_set[start:start + batch_size]

            xs, ys = [], []
            for file_name in batch_files:
                ecg = load_hdf5(input_dir / file_name)
                x, y = prepare_patient(ecg, method, reform_mode,
                                        source_leads, inputs,
                                        outputs, time_step)
                xs.append(x)
                ys.append(y)

            yield np.vstack(xs), np.vstack(ys)

    return train_model(make_batches, epochs=epochs,
                       max_iter_per_batch=max_iter_per_batch,
                       eta0=eta0, seed=seed)


# %% The Zenodo way: give it the folder and the randomised csv
def train_from_zenodo(zenodo_dir, exams_csv, method='wmlr',
                      reform_mode='sigmoid', source_leads=(0, 1, 8),
                      time_step=100, max_iter_per_batch=1,
                      batch_size=50, epochs=2, eta0=0.01, seed=17,
                      inputs=(0, 1, 8, 12, 13, 14),
                      outputs=(6, 7, 9, 10, 11)):
    """
    Train the model directly from the Zenodo CODE-15% files.

    zenodo_dir  - folder holding exams_part*.hdf5
    exams_csv   - csv with exam_id and trace_file columns, e.g.
                  data/randomised_exams.csv. Row order is the
                  training order, so the randomised order is kept.
    Everything else means the same as in train_from_files().

    Patients are loaded one at a time, one batch in memory,
    exactly as train_from_files() does. Returns the fitted regressor.
    """
    exams = pd.read_csv(exams_csv)
    inputs = list(inputs)
    outputs = list(outputs)

    def make_batches():
        for start in range(0, len(exams), batch_size):
            batch = exams.iloc[start:start + batch_size]

            xs, ys = [], []
            for _, row in batch.iterrows():
                ecg = load_zenodo_exam(zenodo_dir, row['trace_file'],
                                       row['exam_id'])
                x, y = prepare_patient(ecg, method, reform_mode,
                                        source_leads, inputs,
                                        outputs, time_step)
                xs.append(x)
                ys.append(y)

            yield np.vstack(xs), np.vstack(ys)

    return train_model(make_batches, epochs=epochs,
                       max_iter_per_batch=max_iter_per_batch,
                       eta0=eta0, seed=seed)


# %% Get the model coefficients out
def get_coefficients(regressor):
    """
    Return (coefficients, intercepts) from a fitted regressor.
    coefficients: (n_outputs, n_inputs), intercepts: (n_outputs,)
    wmlr: 5 x 6. tdlr: 5 x 300. wm_tdlr: 5 x 600.
    """
    coefficients = np.vstack([est.coef_ for est in regressor.estimators_])
    intercepts = np.array([float(np.ravel(est.intercept_)[0])
                           for est in regressor.estimators_])
    return coefficients, intercepts
