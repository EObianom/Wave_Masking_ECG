# %% Import libraries
import math
from pathlib import Path
import random
import re
from model.testing import test_from_files
from model.training import train_from_files, get_coefficients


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
epochs = 2#1000                 # Maximum number of epochs
patience = 10                   # Early stopping patience
max_iter_per_batch = 1#000      # Max iterations during partial_fit per batch
test_start = 0.8
test_finish = 1.0

# declare the required inputs and outputs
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
regressor = train_from_files(train_set, input_dir, reform_mode='sigmoid', epochs=2)
coefficients, intercepts = get_coefficients(regressor)
print("Coefficients:", coefficients)
print("Intercepts:", intercepts)


# %% Test model
results = test_from_files(regressor, test_set, input_dir)


#%% Evaluate model


#%% Plot results
