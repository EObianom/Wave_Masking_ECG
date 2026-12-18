"""
@author: Ekenedrichukwu Obianom
"""

## importing the libraries
import numpy as np
from Wave_Masking.signal_alter import Reform
from pathlib import Path
from scipy.signal import resample
from sklearn.linear_model import SGDRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import root_mean_squared_error
import h5py, re, random, csv, math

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

def extract_psclr_ecg(patient_num, x_1, y_1, time_step = 100):
    
    sample_length = int(x_1.shape[0]/patient_num)
    x_2 = []
    y = []
    for patient in range(patient_num):
        row_level = sample_length*patient
        
        for num in range(time_step + row_level, sample_length*(patient + 1)):
            x_2.append(x_1[num-time_step:num, :])
            y.append(y_1[num, :])
            
    x_2, y = np.array(x_2), np.array(y)
    x = x_2.reshape(x_2.shape[0], -1)
    
    return x, y


## importing the dataset
# Specify the directory path
path = 'C:/Users/eno3/OneDrive - University of Leicester/Database/code 15%/no_disease/trials'
directory = Path(path)

# List all files and subdirectories in the specified directory
files = [entry.name for entry in directory.iterdir()]
files.sort(key=lambda x: int(re.match(r'(\d+)', x).group(1)))

## declare important variables
reform_mode = 'zero'
number_of_patients = len(files)
column_size = 15 # 12 for the ECG, 3 for the padded leads
batch_size = 50              # Mini-batch size
epochs = 2                  # Maximum number of epochs
patience = 10                  # Early stopping patience
max_iter_per_batch = 1       # Max iterations during partial_fit per batch
validation_progress = []

# Early stopping criteria
best_val_loss = float('inf')
best_epoch = 0
no_improvement_count = 0

# declare the required inputs and outputs
inputs = [0, 1, 8, 12, 13, 14]
outputs = [6, 7, 9, 10, 11]

# Randomise the train test validation 70, 15, 15
# indexes = list(range(len(files)))
# random.shuffle(indexes)
csv_file_path = 'randomized index.csv'
# Initialize an empty list to store the CSV data
data = []
# Open and read the CSV file
with open(csv_file_path, mode='r') as file:
    reader = csv.reader(file)
    # Iterate over each row and append it to the data list
    for row in reader:
        data=row
indexes = [int(item) for item in data]
train_set = [files[i] for i in indexes[:int(len(indexes)*0.7)]]
test_set = [files[i] for i in indexes[int(len(indexes)*0.7):int(len(indexes)*0.85)]]
validation_list = [files[i] for i in indexes[int(len(indexes)*0.85):]]

# Calculate the number of mini-batches
n_batches = math.ceil(len(train_set) / batch_size)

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
                batch_size = j
                break
            ecg = extract_reform_ecg(patient, train_set, path, reform = reform_mode)
            dataset = np.vstack((dataset, ecg))
        
        # Divide batch into x and y       
        x_batch = dataset[:, inputs]
        y_batch = dataset[:, outputs]
        
        # Extract the PSC
        x_batch, y_batch = extract_psclr_ecg(batch_size, x_batch, y_batch, time_step = 100)
        
        # Perform partial fitting for each mini-batch
        for k in range(max_iter_per_batch):
            regressor.partial_fit(x_batch, y_batch)
            print(f'Fitting iteration {k + 1}/{max_iter_per_batch} of batch {i + 1}/{n_batches} of epoch {epoch + 1}/{epochs} done.')

    # Perform validation for each epoch
    # Initialize variables to accumulate total loss and sample count
    total_loss = 0
    
    # Perform validation in batches
    for i in range(len(validation_list)):
        ecg = extract_reform_ecg(i, validation_list, path, reform = reform_mode)
        # Divide batch into x and y     
        x_val = ecg[:, inputs]
        y_val = ecg[:, outputs]
            
        # Extract the PSC
        x_val, y_val = extract_psclr_ecg(1, x_val, y_val, time_step = 100)
        
        # Predict and calculate batch loss
        y_batch_pred = regressor.predict(x_val)
        batch_loss = root_mean_squared_error(y_val, y_batch_pred)  # RMSE as an example
    
        # Accumulate batch loss weighted by number of samples in the batch
        total_loss += batch_loss
    
    # After all batches, calculate the average loss
    final_val_loss = total_loss / len(validation_list)
    validation_progress.append(final_val_loss)
    
    print(f"Epoch {epoch + 1}/{epochs} - Validation Loss: {final_val_loss}")

    # Early stopping check
    if final_val_loss < best_val_loss:
        best_val_loss = final_val_loss
        best_epoch = epoch
        no_improvement_count = 0
    else:
        no_improvement_count += 1

    # If no improvement for 'patience' epochs, stop training
    if no_improvement_count >= patience:
        print(f"Early stopping triggered at epoch {epoch + 1}. Best epoch: {best_epoch + 1} with validation loss: {best_val_loss}")
        break

# Final evaluation
print(f"Training completed. Best validation loss: {best_val_loss}")
# Save the validation to a text file
with open('Validations_for_wmlr_psclr.csv', mode='w', newline='') as file:
    writer = csv.writer(file)
    # Write all rows from the list
    writer.writerow(validation_progress)

## Test results
print("Now Testing")
Test_results = []
for i in range(len(test_set)):
    ecg = extract_reform_ecg(i, test_set, path, reform = reform_mode)
    # Divide batch into x and y     
    x_test = ecg[:, inputs]
    y_test = ecg[:, outputs]

    # Extract the PSC
    x_test, y_test = extract_psclr_ecg(1, x_test, y_test, time_step = 100)
    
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
    
# Save the coefficients to a text file
with open('Test_results_for_wmlr_psclr.csv', mode='w', newline='') as file:
    writer = csv.writer(file)
    # Write all rows from the list
    writer.writerows(Test_results)
    
transposed_data = zip(*Test_results)
# Calculate average for each column
column_averages = [sum(column) / len(column) for column in transposed_data]

# Save the coefficients to a text file
with open('Test_averages_for_wmlr_psclr.csv', mode='w', newline='') as file:
    writer = csv.writer(file)
    # Write all rows from the list
    writer.writerow(column_averages)
    
print("Testing completed and saved.")

# Save the coefficients to a text file
with open('model_coefficients_for_wmlr_psclr.txt', 'w') as f:
    for idx, estimator in enumerate(regressor.estimators_):
        # Write the coefficients (converted to a string) to the file
        np.savetxt(f, estimator.coef_.reshape(1, -1))
        f.write("\n")
        # Save intercept
        np.savetxt(f, estimator.intercept_.reshape(1, -1))
        f.write("\n")
        
# Save reconstruction
with open('y_pred_for_wmlr_psclr.csv', mode='w', newline='') as file:
    writer = csv.writer(file)
    # Write all rows from the list
    writer.writerows(y_pred)
    
        
import matplotlib.pyplot as plt

x = np.arange(1200, 1400) / 500  # 500 samples per second

# Plot results
plt.figure(dpi=500)
plt.plot(x, y_test[1100:1300, 4], color='blue', label='Original')
plt.plot(x, y_pred[1100:1300, 4], color='red', label='Predicted')
plt.title('Lead V1')
plt.xlabel('Time (s)')
plt.ylabel('mV')
plt.legend()
plt.show()