"""
@author: Ekenedrichukwu Obianom
"""

# %%
## importing the libraries
import numpy as np
from Wave_Masking.signal_alter import Reform
from pathlib import Path
from scipy.signal import resample
from sklearn.linear_model import SGDRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import root_mean_squared_error
import h5py, re, random, csv, math

# %%
## important variables
# Anchors to the main wave-masking-ecg/ root folder
REPO_ROOT = Path(__file__).resolve().parents[0] if "__file__" in globals() else Path.cwd()
if REPO_ROOT.name == "scripts":
    REPO_ROOT = REPO_ROOT.parent
output_dir = REPO_ROOT / "outputs"
output_dir.mkdir(parents=True, exist_ok=True)
path = "data/sample"        # Specify the directory path
reform_mode = 'sigmoid'
column_size = 15 # 12 for the ECG, 3 for the padded leads
batch_size = 50              # Mini-batch size
epochs = 2#1000                  # Maximum number of epochs
patience = 10                  # Early stopping patience
max_iter_per_batch = 1#000       # Max iterations during partial_fit per batch
test_start = 0.8
test_finish = 1.0

# declare the required inputs and outputs
inputs = [0, 1, 8, 12, 13, 14]
outputs = [6, 7, 9, 10, 11]

def extract_reform_ecg(patient, files, path, reform = None):
    
    # signal is already in mV
    f = h5py.File((path + '/' + files[patient]), 'r')
            
    # Get ids
    ecg = np.array(f['filtered']).T
    baseline = np.array(f['baseline']).T
    fpt = np.array(f['FPT']).T
    
    if reform == 'zero':
        # for zero-padding:
        template = Reform(ECG=ecg[:,[0, 1, 8]],FPT=fpt)
        padded_signal = template.zero_pad(section='PQRS', lead=[0], speech=False)
        
        template = Reform(ECG=padded_signal,FPT=fpt, baseline=baseline)
        padded_signal = template.zero_pad(section='QRST', lead=[1], speech=False)
    
        template = Reform(ECG=padded_signal,FPT=fpt, baseline=baseline)
        padded_signal = template.zero_pad(section='TP', lead=[2], speech=False)
        
    elif reform == 'sigmoid':
        # for sigmoid-padding:
        template = Reform(ECG=ecg[:,[0, 1, 8]],FPT=fpt)
        padded_signal = template.sigmoid_pad(section='PQRS', lead=[0], speech=False)
        
        template = Reform(ECG=padded_signal,FPT=fpt, baseline=baseline)
        padded_signal = template.sigmoid_pad(section='QRST', lead=[1], speech=False)
    
        template = Reform(ECG=padded_signal,FPT=fpt, baseline=baseline)
        padded_signal = template.sigmoid_pad(section='TP', lead=[2], speech=False)
    
    elif reform == 'base':
        # for baseline-padding:
        template = Reform(ECG=ecg[:,[0, 1, 8]],FPT=fpt, baseline=baseline)
        padded_signal = template.baseline_pad(section='PQRS', lead=[0], speech=False)
        
        template = Reform(ECG=padded_signal,FPT=fpt, baseline=baseline)
        padded_signal = template.baseline_pad(section='QRST', lead=[1], speech=False)
    
        template = Reform(ECG=padded_signal,FPT=fpt, baseline=baseline)
        padded_signal = template.baseline_pad(section='TP', lead=[2], speech=False)
        
    else:
        raise ValueError('Wrong reform method was chosen !!!')
        
    ecg = np.hstack((ecg, padded_signal))
    
    return ecg


# %%
## importing the dataset
directory = Path(path)

# List all files and subdirectories in the specified directory
files = [entry.name for entry in directory.iterdir()]
files.sort(key=lambda x: int(re.match(r'(\d+)', x).group(1)))

# %%
# Randomise the train test 80, 20
indexes = list(range(len(files)))
random.shuffle(indexes)
# csv_file_path = 'randomized index.csv'
# Initialize an empty list to store the CSV data
# data = []
# # # Open and read the CSV file
# with open(csv_file_path, mode='r') as file:
#     reader = csv.reader(file)
#     # Iterate over each row and append it to the data list
#     for row in reader:
#         data=row
# indexes = [int(item) for item in data]

# Separate training and testing set

test_set = [files[i] for i in indexes[int(len(indexes)*test_start):int(len(indexes)*test_finish)]]
train_set = [files[i] for i in indexes if files[i] not in set(test_set)]

# Calculate the number of mini-batches
n_batches = math.ceil(len(train_set) / batch_size)

# %%
## Training loop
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

# %%
## Test results
print("Now Testing")
Test_results = []
for i in range(len(test_set)):
    ecg = extract_reform_ecg(i, test_set, path, reform = reform_mode)
    # Divide batch into x and y     
    x_test = ecg[:, inputs]
    y_test = ecg[:, outputs]
    
    # Predict and calculate batch loss
    y_pred = regressor.predict(x_test)
    
    correlation_list = []
    rmse_list = []
    for j in range(y_pred.shape[1]):
        r = np.corrcoef(y_test[:,j], y_pred[:,j])[0, 1]
        correlation_list.append(r)
        
        rmse = np.sqrt(np.mean((y_test[:,j] - y_pred[:,j]) ** 2))
        rmse_list.append(rmse)
        
    Test_results.append(correlation_list + rmse_list)
    print(f"Testing {i+1}/{len(test_set)} done.")
        
# Save the patient's results to a CSV file
with open(output_dir / f'y_pred_for_{reform_mode}.csv', mode='w', newline='') as file:
    writer = csv.writer(file)
    # Write all rows from the list
    writer.writerows(y_pred)
    
with open(output_dir / f'y_test_for_{reform_mode}.csv', mode='w', newline='') as file:
    writer = csv.writer(file)
    # Write all rows from the list
    writer.writerows(y_test)
    
# Save the results to a text file
with open(output_dir / f'Test_results_for_{reform_mode}.csv', mode='w', newline='') as file:
    writer = csv.writer(file)
    # Write all rows from the list
    writer.writerows(Test_results)
    
transposed_data = zip(*Test_results)
# Calculate average for each column
column_averages = [sum(column) / len(column) for column in transposed_data]

# Save the test averages to a CSV file
with open(output_dir / f'Test_averages_for_{reform_mode}.csv', mode='w', newline='') as file:
    writer = csv.writer(file)
    # Write all rows from the list
    writer.writerow(column_averages)
    
print("Testing completed and saved.")

# Save the coefficients to a text file
with open(output_dir / f'model_coefficients_for_{reform_mode}.txt', 'w') as f:
    for idx, estimator in enumerate(regressor.estimators_):
        # Write the coefficients (converted to a string) to the file
        np.savetxt(f, estimator.coef_.reshape(1, -1))
        f.write("\n")
        # Save intercept
        np.savetxt(f, estimator.intercept_.reshape(1, -1))
        f.write("\n")


import matplotlib.pyplot as plt

# %%
x = np.arange(len(y_test)) / 500  # 500 samples per second

# Plot results
plt.figure(dpi=500)
plt.plot(x, y_test[:, 4], color='blue', label='Original')
plt.plot(x, y_pred[:, 4], color='red', label='Predicted')
plt.title('Lead V1')
plt.xlabel('Time (s)')
plt.ylabel('mV')
plt.legend()
plt.show()

