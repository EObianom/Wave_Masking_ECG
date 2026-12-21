# %% Import libraries
import math
from pathlib import Path
import random
import re
import pandas as pd
import numpy as np
from model.testing import test_from_files
from model.training import train_from_files, get_coefficients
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

# Define model parameters
reform_mode = 'sigmoid'
column_size = 15                # 12 for the ECG, 3 for the padded leads
batch_size = 50                 # Mini-batch size
epochs = 2#0                    # Maximum number of epochs
patience = 10                   # Early stopping patience
max_iter_per_batch = 1#000      # Max iterations during partial_fit per batch
test_start = 0.8
test_finish = 1.0

# declare the required inputs and outputs
wave_masked_leads = [0, 1, 8]  # Leads I, II, V3
inputs = [0, 1, 8, 12, 13, 14]  # Leads I, II, V3 and padded leads
outputs = [6, 7, 9, 10, 11]     # Leads V1, V2, V4, V5, V6


# %% Load dataset
files = [entry.name for entry in input_dir.iterdir()]
files.sort(key=lambda x: int(re.match(r'(\d+)', x).group(1)))

# Randomly shuffle the files for training and testing
indexes = list(range(len(files)))
random.shuffle(indexes)

# Separate the shuffled indexes into training and testing sets
test_set = [files[i] for i in indexes[int(len(indexes)*test_start):int(len(indexes)*test_finish)]]
train_set = [files[i] for i in indexes if files[i] not in set(test_set)]

# Calculate the number of mini-batches for training and testing
n_batches = math.ceil(len(train_set) / batch_size)


# %% Train model
regressor = train_from_files(train_set, input_dir, reform_mode=reform_mode, epochs=epochs, 
                             batch_size=batch_size, inputs=inputs, outputs=outputs)
coefficients, intercepts = get_coefficients(regressor)
print("Coefficients:", coefficients)
print("Intercepts:", intercepts)


# %% Test model and evaluate results
results = test_from_files(regressor, test_set, input_dir, reform_mode=reform_mode, 
                          inputs=inputs, outputs=outputs)


# %% Save results to Excel
np.savez(
    output_dir / f"model_coefficients_for_{reform_mode}_wmlr.npz",
    coefficients=coefficients,                      # 5 x 6
    intercepts=intercepts,                          # 5
    inputs=np.array(inputs),                        # [0, 1, 8, 12, 13, 14]
    outputs=np.array(outputs),                      # [6, 7, 9, 10, 11]
    wave_masked_leads=np.array(wave_masked_leads),  # [0, 1, 8]
    reform_mode=reform_mode,
)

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
 
# %%
