# -*- coding: utf-8 -*-
"""
Created on Wed Mar 19 22:22:35 2025

@author: eno3
"""

import numpy as np
import matplotlib.pyplot as plt
from Wave_Masking.signal_alter import Reform
import h5py, re
from pathlib import Path

# Function to extract ECG with different reform methods
def extract_reform_ecg(patient, files, path, reform=None):
    f = h5py.File((path + '/' + files[patient]), 'r')
    ecg = np.array(f['filtered']).T
    baseline = np.array(f['baseline']).T
    fpt = np.array(f['FPT']).T

    if reform == 'zero':
        template = Reform(ECG=ecg[:, [0, 1, 8]], FPT=fpt)
        padded_signal = template.zero_pad(section='PQRS', lead=[0], speech=False)
        template = Reform(ECG=padded_signal, FPT=fpt, baseline=baseline)
        padded_signal = template.zero_pad(section='QRST', lead=[1], speech=False)
        template = Reform(ECG=padded_signal, FPT=fpt, baseline=baseline)
        padded_signal = template.zero_pad(section='TP', lead=[2], speech=False)
    elif reform == 'sigmoid':
        template = Reform(ECG=ecg[:, [0, 1, 8]], FPT=fpt)
        padded_signal = template.sigmoid_pad(section='PQRS', lead=[0], speech=False)
        template = Reform(ECG=padded_signal, FPT=fpt, baseline=baseline)
        padded_signal = template.sigmoid_pad(section='QRST', lead=[1], speech=False)
        template = Reform(ECG=padded_signal, FPT=fpt, baseline=baseline)
        padded_signal = template.sigmoid_pad(section='TP', lead=[2], speech=False)
    elif reform == 'base':
        template = Reform(ECG=ecg[:, [0, 1, 8]], FPT=fpt, baseline=baseline)
        padded_signal = template.baseline_pad(section='PQRS', lead=[0], speech=False)
        template = Reform(ECG=padded_signal, FPT=fpt, baseline=baseline)
        padded_signal = template.baseline_pad(section='QRST', lead=[1], speech=False)
        template = Reform(ECG=padded_signal, FPT=fpt, baseline=baseline)
        padded_signal = template.baseline_pad(section='TP', lead=[2], speech=False)
    else:
        raise ValueError('Wrong reform method was chosen !!!')
    
    return padded_signal, ecg


path = "C:/Users/eno3/OneDrive - University of Leicester/Database/code 15%/no_disease/working_group"
directory = Path(path)

# List all files and subdirectories in the specified directory
files = [entry.name for entry in directory.iterdir()]
files.sort(key=lambda x: int(re.match(r'(\d+)', x).group(1)))

# Parameters
fs = 500  # Sampling frequency in Hz
duration = 4  # seconds
patient = 4
begin = 1000

# Apply different reform methods
reform_methods = ['zero', 'sigmoid', 'base']
reform_names = ['Zero-padded', 'Sigmoid-padded', 'Baseline-padded']
reform_results = [extract_reform_ecg(patient, files, path, reform=method) for method in reform_methods]
reform_ecgs = [result[0] for result in reform_results]
original_ecg = reform_results[0][1]  # Extract original ECG

# Generate time vector
t = np.linspace(0, duration, fs * duration)

# Plotting
plt.figure(figsize=(9, 5))

offset = 2  # Offset for better visualization
plt.plot(t, original_ecg[begin: begin + fs * duration, 0] + len(reform_methods) * offset, label="Original ECG", color='k', linewidth=2)

for i, (label, reform_ecg) in enumerate(zip(reform_names, reform_ecgs)):
    plt.plot(t, reform_ecg[begin: begin + fs * duration, 0] + i * offset, label=label)

plt.xlabel("Time (s)")
plt.title("ECG Signal with Different Padding Techniques for Masking the QRS Complex")
plt.yticks([])  # Remove y-axis labels
plt.legend()
plt.grid()
plt.show()
