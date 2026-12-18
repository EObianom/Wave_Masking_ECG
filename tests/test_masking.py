"""
@author: Ekenedrichukwu Obianom
"""

from Wave_Masking.signal_alter import Reform
import h5py
import numpy as np
import matplotlib.pyplot as plt

path = 'C:/Users/eno3.UOL/OneDrive - University of Leicester/Database/code 15%/no_disease/trials/14250a.h5'#"1206a.h5"

f = h5py.File(path, 'r')

# Get ids
ecg = np.array(f['filtered']).T
baseline = np.array(f['baseline']).T
fpt = np.array(f['FPT']).T

plt.plot(ecg[1000:2000, 9], label='Original Signal', color='blue')
plt.title('Original Signal')
plt.show()

template = Reform(ECG=ecg[:,[0, 1, 9]],FPT=fpt, baseline=baseline)

# for zero-padding:
zero_padded_signal = template.zero_pad(section='TP', lead=[2])

plt.plot(zero_padded_signal[1000:2000, 2], label='Zero Padded Signal', color='blue')
plt.title('Zero Padded Signal')
plt.show()

# for sigmoid-padding:
sigmoid_padded_signal = template.sigmoid_pad(section='TP', lead=[2])

plt.plot(sigmoid_padded_signal[1000:2000, 2], label='Sigmoid Padded Signal', color='blue')
plt.title('Sigmoid Padded Signal')
plt.show()

# for baseline-padding:
baseline_padded_signal = template.baseline_pad(section='TP', lead=[2])
    
plt.plot(baseline_padded_signal[1000:2000, 2], label='Baseline Padded Signal', color='blue')
plt.title('Baseline Padded Signal')
plt.show()