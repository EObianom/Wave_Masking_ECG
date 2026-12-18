import os
import glob
import numpy as np
import matplotlib.pyplot as plt

# Path to your data folder
data_folder = "C:/Users/eno3/OneDrive - University of Leicester/Personal Work/27. ECG Reconstruction Extension/Linear Best Method"

# Load y_test
y_test = np.loadtxt(os.path.join(data_folder, 'y_test.csv'), delimiter=',')

# Time axis for 500 samples/sec
x = np.arange(0, 500) / 500

# Load y_pred files
y_pred_files = glob.glob(os.path.join(data_folder, 'y_pred*.csv'))

# Sort files for consistency
y_pred_files.sort()

# Name mapping
display_names = {
    'zero': 'WMZ',
    'base': 'WMB',
    'sigmoid': 'WMS',
    'wmlr_psclr': 'WM_TD',
    'psclr': 'TD'
}

# Order y_pred_files based on keys in display_names
ordered_keys = ['zero', 'base', 'sigmoid', 'psclr', 'wmlr_psclr']
ordered_files = []
for key in ordered_keys:
    for file in y_pred_files:
        if file.endswith(key + '.csv'):
            ordered_files.append(file)
            break

y_pred_files = ordered_files[::-1]

# Plot setup
fig = plt.figure(figsize=(15, 30), dpi=500)
ax = fig.add_subplot(111)
vertical_offset = 2.0  # Space between plots

# Loop through each prediction file and plot with vertical offset
for i, filepath in enumerate(y_pred_files):
    filename = os.path.basename(filepath)
    y_pred = np.loadtxt(filepath, delimiter=',')

    if filename.endswith('psclr.csv'):
        pred_segment = y_pred[1000:1500, 4]
    else:
        pred_segment = y_pred[1100:1600, 4]
    
    test_segment = y_test[1100:1600, 4]

    offset = i * vertical_offset
    ax.plot(x, test_segment + offset, color='blue', linewidth=5)
    ax.plot(x, pred_segment + offset, color='red', linewidth=5)
    
    for key, name in display_names.items():
        if filename.endswith(key + '.csv'):
            label = name
            break
    else:
        label = filename.replace('.csv', '')

    ax.text(x[-1] + 0.01, offset, label, va='center', fontsize=30)

# Formatting
plt.yticks([])
plt.xticks([])
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_visible(False)
ax.spines['bottom'].set_visible(False)
plt.tight_layout()
plt.show()
