"""
@author: Dr. Ekenedirichukwu Obianom

HOW TO USE
-----------
This module trains the wave-masking linear regression model.

There are two functions, because there are two kinds of users:

    train_from_files(...)   <- start here, the easy way
        Give it the list of training files and the folder they
        are in. It loads each file, extracts baseline and FPT,
        applies the wave masking, and trains the model.
        Data is read one batch at a time, so the whole dataset
        is never held in memory.

    train_model(make_batches, ...)
        The training loop on its own. It only works with NumPy
        arrays and does not read files. Use this if your data
        is not in HDF5 files, or you want to prepare the
        batches yourself.

    get_coefficients(regressor)
        Returns (coefficients, intercepts) from a fitted model.

sample code:
------------
    regressor = train_from_files(train_set, input_dir,
                                 reform_mode='sigmoid', epochs=2)
    coefficients, intercepts = get_coefficients(regressor)
    y_pred = regressor.predict(x_test)
"""

# %% Load libraries
import numpy as np
from sklearn.linear_model import SGDRegressor
from sklearn.multioutput import MultiOutputRegressor

from wave_masking.data_extraction import filter_ecg, load_hdf5, extract_baseline_fpt
from wave_masking.signal_alter import reform_ecg


# %% The training loop on its own (arrays only, no files)
def train_model(make_batches, epochs=2, eta0=0.01, seed=17):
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
            regressor.partial_fit(x_batch, y_batch)
            print(f"Epoch {epoch + 1}/{epochs}, batch {i + 1} done.")

    return regressor


# %% The easy way: give it files, it does the rest
def train_from_files(train_set, input_dir, reform_mode='sigmoid',
                     source_leads=(0, 1, 8),
                     batch_size=50, epochs=2, eta0=0.01, seed=17,
                     inputs=(0, 1, 8, 12, 13, 14),
                     outputs=(6, 7, 9, 10, 11)):
    """
    Train the model directly from HDF5 files.

    train_set   - list of file names to train on
    input_dir   - folder the files are in
    reform_mode - 'zero', 'sigmoid' or 'base' wave masking
    inputs      - columns used as model inputs
                  (leads I, II, V3 and the 3 padded leads)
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

            patients = []
            for file_name in batch_files:
                ecg = load_hdf5(input_dir / file_name)
                filtered_ecg = filter_ecg(ecg)  # Filter the ECG signal before extracting baseline and FPT
                result = extract_baseline_fpt(filtered_ecg)
                masked = reform_ecg(result, reform_mode, source_leads=source_leads)  # 5000 x 15
                patients.append(masked)

            dataset = np.vstack(patients)
            yield dataset[:, inputs], dataset[:, outputs]

    return train_model(make_batches, epochs=epochs, eta0=eta0, seed=seed)


# %% Get the model coefficients out
def get_coefficients(regressor):
    """
    Return (coefficients, intercepts) from a fitted regressor.
    coefficients: (n_outputs, n_inputs), intercepts: (n_outputs,)
    """
    coefficients = np.vstack([est.coef_ for est in regressor.estimators_])
    intercepts = np.array([float(np.ravel(est.intercept_)[0])
                           for est in regressor.estimators_])
    return coefficients, intercepts
