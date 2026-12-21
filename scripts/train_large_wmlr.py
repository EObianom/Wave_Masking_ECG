# %% Import libraries
from pathlib import Path

import numpy as np

from model.training import get_coefficients, train_from_zenodo


# %% Declare variables
# Define dataset path and output directory
REPO_ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
output_dir = REPO_ROOT / "weights"
output_dir.mkdir(parents=True, exist_ok=True)
zenodo_dir = Path("D:/PhD Period/Database/code 15%")
randomised_csv = REPO_ROOT / "data" / "randomised_exams.csv"

# Choose the model: 'wmlr', 'tdlr' or 'wm_tdlr'
method = 'wmlr'

# Define model parameters
# reform_mode is used by wmlr and wm_tdlr. The original
# wm_tdlr work used 'zero'; wmlr used 'sigmoid'.
reform_mode = 'sigmoid'
time_step = 100                 # Past samples seen (tdlr, wm_tdlr)
epochs = 3                      # Maximum number of epochs
max_iter_per_batch = 100        # Max iterations during partial_fit per batch

# Batch size depends on the method. wmlr batches are small
# (5000 x 6 per patient), so 500 fits. tdlr and wm_tdlr
# batches hold 4900 x 300 / 4900 x 600 per patient - a batch
# of 500 would need tens of GB. Keep those at 10.
if method == 'wmlr':
    batch_size = 500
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


# %% Train model on all the randomised data
regressor = train_from_zenodo(zenodo_dir, randomised_csv, method=method,
                              reform_mode=reform_mode, time_step=time_step,
                              epochs=epochs, batch_size=batch_size,
                              max_iter_per_batch=max_iter_per_batch,
                              inputs=inputs, outputs=outputs)
coefficients, intercepts = get_coefficients(regressor)
print("Coefficients shape:", coefficients.shape)
print("Intercepts:", intercepts)


# %% Save the public model
# Trained on all 10,000 patients, so there is no held-out
# test here - test metrics come from train_test_lr.py.
# The method (and reform_mode where it applies) is in the
# filename and inside the file, so test_lr.py can read it.
if method == 'tdlr':
    label = 'tdlr'
else:
    label = f"{method}_{reform_mode}"

np.savez(
    output_dir / f"model_coefficients_for_{label}_all_data.npz",
    coefficients=coefficients,
    intercepts=intercepts,
    inputs=np.array(inputs),
    outputs=np.array(outputs),
    wave_masked_leads=np.array(wave_masked_leads),
    method=method,
    reform_mode=reform_mode,
    time_step=time_step,
    trained_on='all_data',
    epochs=epochs,
    batch_size=batch_size,
    max_iter_per_batch=max_iter_per_batch,
)
print(f"Saved weights/model_coefficients_for_{label}_all_data.npz")

# %% for zero
#############################################################################################################
# Choose the model: 'wmlr', 'tdlr' or 'wm_tdlr'
method = 'wmlr'

# Define model parameters
# reform_mode is used by wmlr and wm_tdlr. The original
# wm_tdlr work used 'zero'; wmlr used 'sigmoid'.
reform_mode = 'zero'
time_step = 100                 # Past samples seen (tdlr, wm_tdlr)
epochs = 3                      # Maximum number of epochs
max_iter_per_batch = 100        # Max iterations during partial_fit per batch

# Batch size depends on the method. wmlr batches are small
# (5000 x 6 per patient), so 500 fits. tdlr and wm_tdlr
# batches hold 4900 x 300 / 4900 x 600 per patient - a batch
# of 500 would need tens of GB. Keep those at 10.
if method == 'wmlr':
    batch_size = 500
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


# %% Train model on all the randomised data
regressor = train_from_zenodo(zenodo_dir, randomised_csv, method=method,
                              reform_mode=reform_mode, time_step=time_step,
                              epochs=epochs, batch_size=batch_size,
                              max_iter_per_batch=max_iter_per_batch,
                              inputs=inputs, outputs=outputs)
coefficients, intercepts = get_coefficients(regressor)
print("Coefficients shape:", coefficients.shape)
print("Intercepts:", intercepts)


# %% Save the public model
# Trained on all 10,000 patients, so there is no held-out
# test here - test metrics come from train_test_lr.py.
# The method (and reform_mode where it applies) is in the
# filename and inside the file, so test_lr.py can read it.
if method == 'tdlr':
    label = 'tdlr'
else:
    label = f"{method}_{reform_mode}"

np.savez(
    output_dir / f"model_coefficients_for_{label}_all_data.npz",
    coefficients=coefficients,
    intercepts=intercepts,
    inputs=np.array(inputs),
    outputs=np.array(outputs),
    wave_masked_leads=np.array(wave_masked_leads),
    method=method,
    reform_mode=reform_mode,
    time_step=time_step,
    trained_on='all_data',
    epochs=epochs,
    batch_size=batch_size,
    max_iter_per_batch=max_iter_per_batch,
)
print(f"Saved weights/model_coefficients_for_{label}_all_data.npz")

# %% for baseline
#############################################################################################################
# Choose the model: 'wmlr', 'tdlr' or 'wm_tdlr'
method = 'wmlr'

# Define model parameters
# reform_mode is used by wmlr and wm_tdlr. The original
# wm_tdlr work used 'zero'; wmlr used 'sigmoid'.
reform_mode = 'base'
time_step = 100                 # Past samples seen (tdlr, wm_tdlr)
epochs = 3                      # Maximum number of epochs
max_iter_per_batch = 100        # Max iterations during partial_fit per batch

# Batch size depends on the method. wmlr batches are small
# (5000 x 6 per patient), so 500 fits. tdlr and wm_tdlr
# batches hold 4900 x 300 / 4900 x 600 per patient - a batch
# of 500 would need tens of GB. Keep those at 10.
if method == 'wmlr':
    batch_size = 500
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


# %% Train model on all the randomised data
regressor = train_from_zenodo(zenodo_dir, randomised_csv, method=method,
                              reform_mode=reform_mode, time_step=time_step,
                              epochs=epochs, batch_size=batch_size,
                              max_iter_per_batch=max_iter_per_batch,
                              inputs=inputs, outputs=outputs)
coefficients, intercepts = get_coefficients(regressor)
print("Coefficients shape:", coefficients.shape)
print("Intercepts:", intercepts)


# %% Save the public model
# Trained on all 10,000 patients, so there is no held-out
# test here - test metrics come from train_test_lr.py.
# The method (and reform_mode where it applies) is in the
# filename and inside the file, so test_lr.py can read it.
if method == 'tdlr':
    label = 'tdlr'
else:
    label = f"{method}_{reform_mode}"

np.savez(
    output_dir / f"model_coefficients_for_{label}_all_data.npz",
    coefficients=coefficients,
    intercepts=intercepts,
    inputs=np.array(inputs),
    outputs=np.array(outputs),
    wave_masked_leads=np.array(wave_masked_leads),
    method=method,
    reform_mode=reform_mode,
    time_step=time_step,
    trained_on='all_data',
    epochs=epochs,
    batch_size=batch_size,
    max_iter_per_batch=max_iter_per_batch,
)
print(f"Saved weights/model_coefficients_for_{label}_all_data.npz")

# %% for tdlr
#############################################################################################################
# Choose the model: 'wmlr', 'tdlr' or 'wm_tdlr'
method = 'tdlr'

# Define model parameters
# reform_mode is used by wmlr and wm_tdlr. The original
# wm_tdlr work used 'zero'; wmlr used 'sigmoid'.
reform_mode = 'zero'
time_step = 100                 # Past samples seen (tdlr, wm_tdlr)
epochs = 3                      # Maximum number of epochs
max_iter_per_batch = 100        # Max iterations during partial_fit per batch

# Batch size depends on the method. wmlr batches are small
# (5000 x 6 per patient), so 500 fits. tdlr and wm_tdlr
# batches hold 4900 x 300 / 4900 x 600 per patient - a batch
# of 500 would need tens of GB. Keep those at 10.
if method == 'wmlr':
    batch_size = 500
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


# %% Train model on all the randomised data
regressor = train_from_zenodo(zenodo_dir, randomised_csv, method=method,
                              reform_mode=reform_mode, time_step=time_step,
                              epochs=epochs, batch_size=batch_size,
                              max_iter_per_batch=max_iter_per_batch,
                              inputs=inputs, outputs=outputs)
coefficients, intercepts = get_coefficients(regressor)
print("Coefficients shape:", coefficients.shape)
print("Intercepts:", intercepts)


# %% Save the public model
# Trained on all 10,000 patients, so there is no held-out
# test here - test metrics come from train_test_lr.py.
# The method (and reform_mode where it applies) is in the
# filename and inside the file, so test_lr.py can read it.
if method == 'tdlr':
    label = 'tdlr'
else:
    label = f"{method}_{reform_mode}"

np.savez(
    output_dir / f"model_coefficients_for_{label}_all_data.npz",
    coefficients=coefficients,
    intercepts=intercepts,
    inputs=np.array(inputs),
    outputs=np.array(outputs),
    wave_masked_leads=np.array(wave_masked_leads),
    method=method,
    reform_mode=reform_mode,
    time_step=time_step,
    trained_on='all_data',
    epochs=epochs,
    batch_size=batch_size,
    max_iter_per_batch=max_iter_per_batch,
)
print(f"Saved weights/model_coefficients_for_{label}_all_data.npz")

# %% for wm_tdlr
#############################################################################################################
# Choose the model: 'wmlr', 'tdlr' or 'wm_tdlr'
method = 'wm_tdlr'

# Define model parameters
# reform_mode is used by wmlr and wm_tdlr. The original
# wm_tdlr work used 'zero'; wmlr used 'sigmoid'.
reform_mode = 'zero'
time_step = 100                 # Past samples seen (tdlr, wm_tdlr)
epochs = 3                      # Maximum number of epochs
max_iter_per_batch = 100        # Max iterations during partial_fit per batch

# Batch size depends on the method. wmlr batches are small
# (5000 x 6 per patient), so 500 fits. tdlr and wm_tdlr
# batches hold 4900 x 300 / 4900 x 600 per patient - a batch
# of 500 would need tens of GB. Keep those at 10.
if method == 'wmlr':
    batch_size = 500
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


# %% Train model on all the randomised data
regressor = train_from_zenodo(zenodo_dir, randomised_csv, method=method,
                              reform_mode=reform_mode, time_step=time_step,
                              epochs=epochs, batch_size=batch_size,
                              max_iter_per_batch=max_iter_per_batch,
                              inputs=inputs, outputs=outputs)
coefficients, intercepts = get_coefficients(regressor)
print("Coefficients shape:", coefficients.shape)
print("Intercepts:", intercepts)


# %% Save the public model
# Trained on all 10,000 patients, so there is no held-out
# test here - test metrics come from train_test_lr.py.
# The method (and reform_mode where it applies) is in the
# filename and inside the file, so test_lr.py can read it.
if method == 'tdlr':
    label = 'tdlr'
else:
    label = f"{method}_{reform_mode}"

np.savez(
    output_dir / f"model_coefficients_for_{label}_all_data.npz",
    coefficients=coefficients,
    intercepts=intercepts,
    inputs=np.array(inputs),
    outputs=np.array(outputs),
    wave_masked_leads=np.array(wave_masked_leads),
    method=method,
    reform_mode=reform_mode,
    time_step=time_step,
    trained_on='all_data',
    epochs=epochs,
    batch_size=batch_size,
    max_iter_per_batch=max_iter_per_batch,
)
print(f"Saved weights/model_coefficients_for_{label}_all_data.npz")
