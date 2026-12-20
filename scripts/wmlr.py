# %% Import libraries
import math
from pathlib import Path
import random
import re


# %% Declare variables
# Define dataset path and output directory
REPO_ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
output_dir = REPO_ROOT / "outputs"
output_dir.mkdir(parents=True, exist_ok=True)
input_dir = REPO_ROOT / "data" / "sample"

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

# Calculate the number of batches for training and testing
n_batches = math.ceil(len(train_set) / batch_size)

# %% Train model
# Initialize SGDRegressor for partial fitting (using stochastic gradient descent)
reg = SGDRegressor(eta0=0.01, random_state=17)
regressor = MultiOutputRegressor(reg)

for epoch in range(epochs):
    # Train in mini-batches
    for i in range(n_batches):
        # Gather the batch dataset
        dataset = np.empty(shape = (0,column_size))
        for j in range(batch_size):
            patient = i * batch_size + j
            if patient > len(train_set) - 1:
                break
            ecg = extract_reform_ecg(patient, train_set, path, reform = reform_mode)
            dataset = np.vstack((dataset, ecg))
        
        # Divide batch into x and y       
        x_batch = dataset[:, inputs]
        y_batch = dataset[:, outputs]

        # Perform partial fitting for each mini-batch
        for k in range(max_iter_per_batch):
            regressor.partial_fit(x_batch, y_batch)
            print(f'Fitting iteration {k + 1}/{max_iter_per_batch} of batch {i + 1}/{n_batches} of epoch {epoch + 1}/{epochs} done.')


#%% Test model


#%% Evaluate model


#%% Plot results


## Helper functions
# extract and reform ecg for a given patient index
def extract_reform_ecg(
        file_path: Path,
        reform: str | None = None,
        source_leads: list[int] | tuple[int, ...] | None = None,
        ) -> np.ndarray:
    """Load an HDF5 ECG record (in mV) and append reform-padded leads."""
    if reform not in REFORM_METHODS:
        raise ValueError(f"Unsupported reform method: {reform!r}")

    method_name = REFORM_METHODS[reform]

    with h5py.File(file_path, "r") as f:
        ecg = np.asarray(f["filtered"]).T
        baseline = np.asarray(f["baseline"]).T
        fpt = np.asarray(f["FPT"]).T

    if ecg.ndim != 2:
        raise ValueError(f"Expected 2D ECG array (samples, leads), got shape {ecg.shape}")

    leads = validate_source_leads(source_leads, num_leads=ecg.shape[1])

    sections = [
        ("PQRS", [0], None),
        ("QRST", [1], baseline),
        ("TP", [2], baseline),
    ]

    current = ecg[:, leads]
    for section, lead, section_baseline in sections:
        reform_kwargs = {"ECG": current, "FPT": fpt}
        if section_baseline is not None:
            reform_kwargs["baseline"] = section_baseline
        template = Reform(**reform_kwargs)
        current = getattr(template, method_name)(section=section, lead=lead, speech=False)

    return np.hstack((ecg, current))
