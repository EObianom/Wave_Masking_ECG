# %% Import libraries
from pathlib import Path
import numpy as np
from model.training import train_from_zenodo, get_coefficients


# %% Declare variables
# Define dataset path and output directory
REPO_ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
output_dir = REPO_ROOT / "weights"
output_dir.mkdir(parents=True, exist_ok=True)
input_dir = REPO_ROOT / "data" / "previous"
zenodo_dir = Path("D:/PhD Period/Database/code 15%")
randomised_csv = REPO_ROOT / "data" / "randomised_exams.csv"

# Define model parameters
reform_mode = 'sigmoid'
batch_size = 500                # Mini-batch size
epochs = 3                      # Maximum number of epochs
max_iter_per_batch = 100        # Max iterations during partial_fit per batch

# declare the required inputs and outputs
wave_masked_leads = [0, 1, 8]   # Leads I, II, V3
inputs = [0, 1, 8, 12, 13, 14]  # Leads I, II, V3 and padded leads
outputs = [6, 7, 9, 10, 11]     # Leads V1, V2, V4, V5, V6


# %% Train model
regressor = train_from_zenodo(zenodo_dir, randomised_csv,
                              reform_mode=reform_mode, epochs=epochs,
                              max_iter_per_batch=max_iter_per_batch,
                              batch_size=batch_size,
                              inputs=inputs, outputs=outputs)
coefficients, intercepts = get_coefficients(regressor)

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
