# %% Load libraries
import pandas as pd
import numpy as np
import random
import re
from pathlib import Path
from model.testing import test_from_files
from wave_masking.data_extraction import load_hdf5, extract_baseline_fpt
from wave_masking.signal_alter import reform_ecg
from wave_masking.plotting import plot_reconstruction
import matplotlib.pyplot as plt


# %% Declare variables
# Define dataset path and output directory
REPO_ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
output_dir = REPO_ROOT / "outputs"
output_dir.mkdir(parents=True, exist_ok=True)
input_dir = REPO_ROOT / "data" / "previous"
reform_mode = 'sigmoid'
test_start = 0.8
test_finish = 1.0


# %% Load dataset
files = [entry.name for entry in input_dir.iterdir()]
files.sort(key=lambda x: int(re.match(r'(\d+)', x).group(1)))

# Randomly shuffle the files for training and testing
indexes = list(range(len(files)))
random.shuffle(indexes)

# Separate the shuffled indexes into training and testing sets
test_set = [files[i] for i in indexes[int(len(indexes)*test_start):int(len(indexes)*test_finish)]]


# %%
saved = np.load(output_dir / "model_coefficients_for_sigmoid.npz")
coefficients = saved['coefficients']
intercepts = saved['intercepts']
inputs = saved['inputs']
outputs = saved['outputs']


# %% Test model and evaluate results
# Rebuild the model from the saved coefficients
class LinearModel:
    """The trained model, rebuilt from saved coefficients.
    predict does the one line: y = x @ coefficients.T + intercepts"""
    def __init__(self, coefficients, intercepts):
        self.coefficients = coefficients
        self.intercepts = intercepts

    def predict(self, x_test):
        return x_test @ self.coefficients.T + self.intercepts

regressor = LinearModel(coefficients, intercepts)

results = test_from_files(regressor, test_set, input_dir)


# %% Save results to Excel
# Per-patient results table
df = pd.DataFrame(results['results'], columns=results['headers'])
df.insert(0, 'file_name', results['file_names'])

# Averages as a second sheet
avg = pd.DataFrame([results['averages']], columns=results['headers'])

with pd.ExcelWriter(output_dir / f"Test_results_for_{reform_mode}_wmlr.xlsx") as writer:
    df.to_excel(writer, sheet_name='per_patient', index=False)
    avg.to_excel(writer, sheet_name='averages', index=False)

# %% Plot one of the results
example_file = test_set[0]
ecg = load_hdf5(input_dir / example_file)
result = extract_baseline_fpt(ecg)
masked = reform_ecg(result, reform_mode=reform_mode)

x_test = masked[:, inputs]
y_test = masked[:, outputs]
y_pred = regressor.predict(x_test)

plot_reconstruction(y_test, y_pred, lead=4, start=1000, stop=3000)
plt.title(f"{example_file} - lead V6, true vs reconstructed")
plt.show()