"""
@author: Dr. Ekenedirichukwu Obianom

Test a saved model without retraining.

Point model_file at a coefficients .npz saved by
train_test_lr.py or train_large_lr.py. The method,
reform_mode and time_step are read from inside the file,
so the test always matches how the model was trained.
Results are saved to outputs/.
"""

# %% Load libraries
import random
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from model.testing import test_from_files
from model.training import prepare_patient
from wave_masking.data_extraction import load_hdf5
from wave_masking.plotting import plot_reconstruction


# %% Declare variables
# Define dataset path and output directory
REPO_ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
output_dir = REPO_ROOT / "outputs"
output_dir.mkdir(parents=True, exist_ok=True)
input_dir = REPO_ROOT / "data" / "sample"

# Which saved model to test. The method, reform_mode and
# time_step are read from inside the file, so the test
# always matches how the model was trained.
model_file = output_dir / "weights" / "model_coefficients_for_wmlr_sigmoid_all_data.npz"

test_start = 0.8
test_finish = 1.0
seed = 17           # Same seed as train_test_lr.py, so this is the same test set


# %% Load the saved model
saved = np.load(model_file)
coefficients = saved['coefficients']
intercepts = saved['intercepts']
inputs = list(saved['inputs'])
outputs = list(saved['outputs'])
wave_masked_leads = list(saved['wave_masked_leads'])
method = str(saved['method'])
reform_mode = str(saved['reform_mode'])
time_step = int(saved['time_step'])
print(f"Testing {method} model, reform_mode={reform_mode}, "
      f"time_step={time_step}, coefficients {coefficients.shape}")


# %% Load dataset
files = [entry.name for entry in input_dir.iterdir() if entry.suffix == '.h5']
files.sort(key=lambda x: int(re.match(r'(\d+)', x).group(1)))

# Randomly shuffle the files, seeded to match train_test_lr.py
indexes = list(range(len(files)))
random.Random(seed).shuffle(indexes)

# Separate the shuffled indexes into the testing set
test_set = [files[i] for i in indexes[int(len(indexes) * test_start):int(len(indexes) * test_finish)]]


# %% Rebuild the model from the saved coefficients
class LinearModel:
    """The trained model, rebuilt from saved coefficients.
    predict does the one line: y = x @ coefficients.T + intercepts"""
    def __init__(self, coefficients, intercepts):
        self.coefficients = coefficients
        self.intercepts = intercepts

    def predict(self, x_test):
        return x_test @ self.coefficients.T + self.intercepts


regressor = LinearModel(coefficients, intercepts)


# %% Test model and evaluate results
results = test_from_files(regressor, test_set, input_dir, method=method,
                          reform_mode=reform_mode, time_step=time_step,
                          inputs=inputs, outputs=outputs)
print("Averages:", dict(zip(results['headers'], results['averages'])))


# %% Save results to Excel
if method == 'tdlr':
    label = 'tdlr'
else:
    label = f"{method}_{reform_mode}"

# Per-patient results table
df = pd.DataFrame(results['results'], columns=results['headers'])
df.insert(0, 'file_name', results['file_names'])

# Averages as a second sheet
avg = pd.DataFrame([results['averages']], columns=results['headers'])

with pd.ExcelWriter(output_dir / f"Test_results_for_{label}.xlsx") as writer:
    df.to_excel(writer, sheet_name='per_patient', index=False)
    avg.to_excel(writer, sheet_name='averages', index=False)


# %% Plot one of the results
example_file = test_set[7]
ecg = load_hdf5(input_dir / example_file)
x_test, y_test = prepare_patient(ecg, method, reform_mode,
                                 tuple(wave_masked_leads), inputs,
                                 outputs, time_step)
y_pred = regressor.predict(x_test)

plot_reconstruction(y_test, y_pred, lead=2, start=1000, stop=3000)
plt.title(f"{example_file} - {label}, lead V1, true vs reconstructed")
plt.show()

# %%
