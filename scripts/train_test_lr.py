"""
@author: Dr. Ekenedirichukwu Obianom

Train and test one of the linear regression models
(wmlr, tdlr or wm_tdlr) on the files in data/previous.

Choose the method below. The files are shuffled with a
fixed seed and split 80/20, so every method is compared
on the same patients. Coefficients and per-patient test
results are saved to outputs/, labelled by method.
"""

# %% Import libraries
import math
import random
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from model.testing import test_from_files
from model.training import get_coefficients, prepare_patient, train_from_files
from wave_masking.data_extraction import load_hdf5
from wave_masking.plotting import plot_reconstruction


# %% Declare variables
# Define dataset path and output directory
REPO_ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
output_dir = REPO_ROOT / "outputs"
output_dir.mkdir(parents=True, exist_ok=True)
input_dir = REPO_ROOT / "data" / "sample"

# Choose the model: 'wmlr', 'tdlr' or 'wm_tdlr'
method = 'wmlr'

# Define model parameters
# reform_mode is used by wmlr and wm_tdlr. The original
# wm_tdlr work used 'zero'; wmlr used 'sigmoid'.
reform_mode = 'sigmoid'
time_step = 100                 # Past samples seen (tdlr, wm_tdlr)
epochs = 2                      # Maximum number of epochs
max_iter_per_batch = 1          # Max iterations during partial_fit per batch
test_start = 0.8
test_finish = 1.0
seed = 17                       # Same seed = same split for every method

# Batch size depends on the method: tdlr and wm_tdlr batches
# hold 4900 x 300 / 4900 x 600 per patient, so keep them small.
if method == 'wmlr':
    batch_size = 50
elif method == 'tdlr':
    batch_size = 10
elif method == 'wm_tdlr':
    batch_size = 10
else:
    raise ValueError(f"Unknown method: {method!r} - use 'wmlr', 'tdlr' or 'wm_tdlr'")

# declare the required inputs and outputs
wave_masked_leads = [0, 1, 8]   # Leads I, II, V3
inputs = [0, 1, 8, 12, 13, 14]  # Leads I, II, V3 and padded leads
outputs = [6, 7, 9, 10, 11]     # Leads V1, V2, V4, V5, V6


# %% Load dataset
files = [entry.name for entry in input_dir.iterdir() if entry.suffix == '.h5']
files.sort(key=lambda x: int(re.match(r'(\d+)', x).group(1)))

# Randomly shuffle the files for training and testing.
# Seeded, so every method is compared on the same patients.
indexes = list(range(len(files)))
random.Random(seed).shuffle(indexes)

# Separate the shuffled indexes into training and testing sets
test_set = [files[i] for i in indexes[int(len(indexes) * test_start):int(len(indexes) * test_finish)]]
train_set = [files[i] for i in indexes if files[i] not in set(test_set)]

# Calculate the number of mini-batches for training
n_batches = math.ceil(len(train_set) / batch_size)
print(f"{method}: {len(train_set)} train, {len(test_set)} test, "
      f"{n_batches} batches of {batch_size}")


# %% Train model
regressor = train_from_files(train_set, input_dir, method=method,
                             reform_mode=reform_mode, time_step=time_step,
                             epochs=epochs, batch_size=batch_size,
                             max_iter_per_batch=max_iter_per_batch,
                             inputs=inputs, outputs=outputs)
coefficients, intercepts = get_coefficients(regressor)
print("Coefficients shape:", coefficients.shape)
print("Intercepts:", intercepts)


# %% Test model and evaluate results
results = test_from_files(regressor, test_set, input_dir, method=method,
                          reform_mode=reform_mode, time_step=time_step,
                          inputs=inputs, outputs=outputs)
print("Averages:", dict(zip(results['headers'], results['averages'])))


# %% Save coefficients and results
# The method (and reform_mode where it applies) is in every
# filename, so one method never overwrites another.
if method == 'tdlr':
    label = 'tdlr'
else:
    label = f"{method}_{reform_mode}"

np.savez(
    output_dir / f"model_coefficients_for_{label}.npz",
    coefficients=coefficients,
    intercepts=intercepts,
    inputs=np.array(inputs),
    outputs=np.array(outputs),
    wave_masked_leads=np.array(wave_masked_leads),
    method=method,
    reform_mode=reform_mode,
    time_step=time_step,
    epochs=epochs,
    batch_size=batch_size,
    max_iter_per_batch=max_iter_per_batch,
    seed=seed,
)

# Per-patient results table
df = pd.DataFrame(results['results'], columns=results['headers'])
df.insert(0, 'file_name', results['file_names'])

# Averages as a second sheet
avg = pd.DataFrame([results['averages']], columns=results['headers'])

with pd.ExcelWriter(output_dir / f"Test_results_for_{label}.xlsx") as writer:
    df.to_excel(writer, sheet_name='per_patient', index=False)
    avg.to_excel(writer, sheet_name='averages', index=False)


# %% Plot one of the results
# Prepared through prepare_patient, exactly as training and
# testing prepared it, whichever method is chosen.
example_file = test_set[0]
ecg = load_hdf5(input_dir / example_file)
x_test, y_test = prepare_patient(ecg, method, reform_mode,
                                 tuple(wave_masked_leads), inputs,
                                 outputs, time_step)
y_pred = regressor.predict(x_test)

plot_reconstruction(y_test, y_pred, lead=4, start=1000, stop=3000)
plt.title(f"{example_file} - {label}, lead V6, true vs reconstructed")
plt.show()
