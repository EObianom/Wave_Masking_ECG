"""
@author: Ekenedrichukwu Obianom

HOW TO USE
-----------
Reform is class to be initialised with:
    ECG - array of doubles where each column represents each lead
    FPT - array holding the fiducial time points for the delinearated ECG:
        column 0: P onset
        column 2: P offset
        column 3: Q onset
        column 7: Q offset
        column 9: T onset
        column 11: T offset
    baseline - array of doubles with the same shape as ECG:
        (this should be included if baseline padding is required)
        This can be any signal that is intended to be used to pad the removed area
        but it was intended to be used for extracted baseline of ECG
    
    sample code:
    ------------
    template = Reform(ECG=ecg_signal,FPT=fpt, baseline=baseline_extracted)
    for zero-padding:
        zero_padded_signal = template.zero_pad(section='TP')
    for sigmoid-padding:
        sigmoid_padded_signal = template.sigmoid_pad(section='TP')
    for baseline-padding:
        baseline_padded_signal = template.baseline_pad(section='TP')
    
    ## for the sample codes:
        lead=None: Default is None, which means every lead will be padded, but
        if a list of values are provided, the columns specified in that list 
        will only be padded
        speech=True: Defaule is True, which means it will tell you when in operation,
        it can be turned of by changing to False
"""

import numpy as np
from collections import Counter

class Reform:
    def __init__(self, ECG, FPT, baseline = None):
        self.ECG = ECG
        self.FPT = FPT
        self.baseline = baseline
    
    def zero_pad(self, section = None, lead = None, speech = True):
        if section == None and section not in ['QRST', 'PQRS', 'TP', 'T', 'P', 'QRS']:
            raise ValueError('Invalid section was chosen')            
        else:
            pad = np.zeros_like(self.ECG) # create the array to pad with
            
            return Reform.removal_runthrough(self, section, lead, pad, speech)
    
    def sigmoid_pad(self, section = None, lead = None, speech = True):
        if section == None and section not in ['QRST', 'PQRS', 'TP', 'T', 'P', 'QRS']:
            raise ValueError('Invalid section was chosen')            
        else:
            if speech: # let the system tell the progress
                print('Padding')
            
            signal = self.ECG.copy()
            lead = lead_list(signal, lead)
            
            # expected columns for the positions of the FPT
            p_start, q_start, t_start = 0, 3, 9
            p_end, q_end, t_end = 2, 7, 11
            for i in range(len(self.FPT)): # run through areas for padding
                # choose locations where sigmoid function should appear
                if section == 'QRST':
                    start_idx, end_idx = self.FPT[i, q_start], self.FPT[i, t_end]
                elif section == 'PQRS':
                    start_idx, end_idx = self.FPT[i, p_start], self.FPT[i, q_end]
                elif section == 'T':
                    start_idx, end_idx = self.FPT[i, t_start], self.FPT[i, t_end]
                elif (section == 'P') or (section == 'TP' and i == 0 ):
                    start_idx, end_idx = self.FPT[i, p_start], self.FPT[i, p_end]
                elif section == 'TP':
                    # since this condition spans across two rows, the first iteration
                    # goes with the 'P' condition, while the last iteration occurs twice 
                    # The second is at the bottom of the for loop
                    start_idx, end_idx = self.FPT[i - 1, t_start], self.FPT[i, p_end]
                elif section == 'QRS':
                    start_idx, end_idx = self.FPT[i, q_start], self.FPT[i, q_end]
                
                start_idx = min(start_idx, (len(signal) - 1))
                end_idx = min(end_idx, (len(signal) - 2))
                if end_idx < start_idx:
                    start_idx, end_idx = end_idx, start_idx
                signal[:, lead] = sigmoidal_replacement(signal[:, lead], int(start_idx), int(end_idx))
                
                if (section == 'TP') and (i == len(self.FPT) - 1):
                    start_idx, end_idx = self.FPT[i, t_start], self.FPT[i, t_end]
                    start_idx = min(start_idx, (len(signal) - 1))
                    # end_idx = max(end_idx, (len(signal) - 2))
                    if end_idx < start_idx or end_idx > len(signal)-2:
                        end_idx = len(signal) - 2

                    signal[:, lead] = sigmoidal_replacement(signal[:, lead], int(start_idx), int(end_idx))
                
            return signal
    
    def baseline_pad(self, section = None, lead = None, speech = True):
        if section == None and section not in ['QRST', 'PQRS', 'TP', 'T', 'P', 'QRS']:
            raise ValueError('Invalid section was chosen')            
        else:
            if self.baseline.shape != self.ECG.shape:
                raise ValueError('Baseline and ECG are of different shapes')
            else:
                pad = self.baseline.copy() # create the array to pad with
                            
            return Reform.removal_runthrough(self, section, lead, pad, speech)
    
    
    ## Removal stage
    def removal_runthrough(self, section, lead, pad, speech):
        if speech: # let the system tell the progress
            print('Padding')
        
        lead = lead_list(self.ECG, lead)
        
        # Perform the necessary padding and return the array that was padded
        if section == 'QRST':
            return Reform.remove_QT(self, lead, pad)
        elif section == 'TP':
            return Reform.remove_TP(self, lead, pad)
        elif section == 'PQRS':
            return Reform.remove_PQ(self, lead, pad)
        elif section == 'T':
            return Reform.remove_T(self, lead, pad)
        elif section == 'P':
            return Reform.remove_P(self, lead, pad)
        elif section == 'QRS':
            return Reform.remove_Q(self, lead, pad)
            
    def remove_QT(self, lead, pad):
        signal = self.ECG.copy()
        q_start, t_end = 3, 11
        
        for i in lead:
            for j in range(len(self.FPT)):
                start_idx, end_idx = self.FPT[j, q_start], self.FPT[j, t_end]
                signal[int(start_idx):int(end_idx) + 1, i] = pad[int(start_idx):int(end_idx) + 1, i]
        
        return signal
            
    def remove_TP(self, lead, pad):
        signal = self.ECG.copy()
        p_start, t_start = 0, 9
        p_end, t_end = 2, 11
        
        for i in lead:
            for j in range(len(self.FPT) + 1):
                if j == 0:
                    start_idx, end_idx = self.FPT[j, p_start], self.FPT[j, p_end]
                elif j == len(self.FPT):
                    start_idx, end_idx = self.FPT[j - 1, t_start], self.FPT[j - 1, t_end]
                else:
                    start_idx, end_idx = self.FPT[j - 1, t_start], self.FPT[j, p_end]
                
                signal[int(start_idx):int(end_idx) + 1, i] = pad[int(start_idx):int(end_idx) + 1, i]
                
        return signal
    
    def remove_PQ(self, lead, pad):
        signal = self.ECG.copy()
        p_start, q_end = 0, 7
        
        for i in lead:
            for j in range(len(self.FPT)):
                start_idx, end_idx = self.FPT[j, p_start], self.FPT[j, q_end]
                signal[int(start_idx):int(end_idx) + 1, i] = pad[int(start_idx):int(end_idx) + 1, i]
                
        return signal
    
    def remove_T(self, lead, pad):
        signal = self.ECG.copy()
        t_start, t_end = 9, 11
        
        for i in lead:
            for j in range(len(self.FPT)):
                start_idx, end_idx = self.FPT[j, t_start], self.FPT[j, t_end]
                signal[int(start_idx):int(end_idx) + 1, i] = pad[int(start_idx):int(end_idx) + 1, i]
                
        return signal
    
    def remove_P(self, lead, pad):
        signal = self.ECG.copy()
        p_start, p_end = 0, 2
        
        for i in lead:
            for j in range(len(self.FPT)):
                start_idx, end_idx = self.FPT[j, p_start], self.FPT[j, p_end]
                signal[int(start_idx):int(end_idx) + 1, i] = pad[int(start_idx):int(end_idx) + 1, i]
                
        return signal
    
    def remove_Q(self, lead, pad):
        signal = self.ECG.copy()
        q_start, q_end = 3, 7
        
        for i in lead:
            for j in range(len(self.FPT)):
                start_idx, end_idx = self.FPT[j, q_start], self.FPT[j, q_end]
                signal[int(start_idx):int(end_idx) + 1, i] = pad[int(start_idx):int(end_idx) + 1, i]
                
        return signal
    
    
## Supporting functions
def sigmoidal_replacement(signal, start_idx, end_idx): # Function to replace a segment with a logistic sigmoidal transition
    """
    Replaces the segment of each signal (column-wise) between start_idx and end_idx with a smooth sigmoidal transition.
    
    Parameters:
    signal (np.array): The original signal (can be multidimensional, where columns are individual signals)
    start_idx (int): The index where replacement should start
    end_idx (int): The index where replacement should end
    
    Returns:
    np.array: Modified signal with the segment replaced
    """
    if signal.ndim == 1: # Ensure dimension of ECG
        signal = signal.reshape(-1, 1)
    signal_modified = signal.copy()
    num_signals = signal.shape[1]  # Number of signals (columns)
    
    for i in range(num_signals):
        # Length of the segment to replace
        segment_length = end_idx - start_idx + 1
        
        # Create an array of evenly spaced points from -6 to 6 for smooth transition
        x = np.linspace(-6, 6, segment_length)
        
        # Apply the logistic sigmoid to create the transition
        transition = 1 / (1 + np.exp(-x))
        
        # Value before the segment (signal at start_idx - 1)
        y1 = signal[start_idx - 1, i]
        
        # Value after the segment (signal at end_idx + 1, i)
        y2 = signal[end_idx + 1, i]
        
        # Replace the segment with a smooth transition between y1 and y2
        signal_modified[start_idx:end_idx + 1, i] = (y2 - y1) * transition + y1
    
    return signal_modified

def lead_list(signal, lead):
    if signal.ndim == 1: # Ensure dimension of ECG
        signal = signal.reshape(-1, 1)
    
    if lead == None:
        return np.arange(signal.shape[1])
    elif not isinstance(lead, list): # if value provided is not a list
        raise ValueError('Lead value not a list')
    elif ((len(lead) > signal.shape[1]) or
            [x for x in lead if not (isinstance(x, int) and not isinstance(x, (list, tuple, set, dict)))]): 
        # if value provided is more than value expected or not in right format
        raise ValueError('Lead value invalid')
    elif [key for key, value in Counter(lead).items() if value > 1]:
        # if list has duplicate values
        raise ValueError('Duplicate lead values invalid')
    elif [item for item in lead if item not in list(range(signal.shape[1] + 1))]:
        # if value provided is greater than number of columns
        raise ValueError('Lead value invalid')
    else:
        return np.array(lead)

def reform_ecg(result, reform_mode='sigmoid', source_leads=(0, 1, 8)):
    """
    Apply wave masking to one patient's ECG.

    result      - dict from extract_baseline_fpt:
                  'ecg' (5000 x 12), 'baseline' (5000 x 3),
                  'fpt' (beats x 13)
    reform_mode - 'zero', 'sigmoid' or 'base'

    Returns a 5000 x 15 array: the original 12 leads in
    columns 0-11, the 3 padded leads (I, II, V3) in
    columns 12-14.
    """
    methods = {
        'zero': 'zero_pad',
        'sigmoid': 'sigmoid_pad',
        'base': 'baseline_pad',
    }
    if reform_mode not in methods:
        raise ValueError('Wrong reform method was chosen !!!')

    ecg = result['ecg']
    baseline = result['baseline']
    fpt = result['fpt']

    # Start from the 3 input leads: I, II, V3
    padded_signal = ecg[:, list(source_leads)]

    # Pad one section per lead, in order
    sections = [('PQRS', [0]), ('QRST', [1]), ('TP', [2])]
    for section, lead in sections:
        template = Reform(ECG=padded_signal, FPT=fpt, baseline=baseline)
        pad = getattr(template, methods[reform_mode])
        padded_signal = pad(section=section, lead=lead, speech=False)

    return np.hstack((ecg, padded_signal))



# %% Build time-delay inputs for one patient
"""
-----------
Time-delay preparation for the TD method.

Unlike wave masking, there is no padding. The model input
for each time point is the recent history of the input
leads: the previous time_step samples, flattened into one
row. The output is the target leads at that time point.

Function:
    time_delay_ecg(ecg, input_leads=(0, 1, 8),
                   outputs=(6, 7, 9, 10, 11), time_step=100)
        ecg          - one patient, 5000 x 12, filtered
        input_leads  - input leads, default I, II, V3
        outputs      - leads to reconstruct, V1, V2, V4, V5, V6
        time_step    - how many past samples the model sees

        Returns (x, y):
            x - (4900, 300)  100 samples x 3 leads, flattened
            y - (4900, 5)    target leads at each time point

        The first time_step samples have no full history,
        so they are dropped: 5000 - 100 = 4900 rows.

sample code:
------------
    ecg = load_hdf5(file_path)
    x, y = time_delay_ecg(ecg)
"""

def time_delay_ecg(ecg, input_leads=(0, 1, 8),
                   outputs=(6, 7, 9, 10, 11), time_step=100):
    """
    Turn one patient's ECG into time-delay training rows.
    Returns (x, y): x is (samples - time_step, time_step * n_leads),
    y is (samples - time_step, n_outputs).
    """
    input_leads = ecg[:, list(input_leads)]        # 5000 x 3
    y = ecg[time_step:, list(outputs)]         # 4900 x 5

    # Sliding windows over the source leads, without copying
    # the signal 100 times: stride tricks give a view, then
    # reshape to one row per time point.
    windows = np.lib.stride_tricks.sliding_window_view(
        input_leads, window_shape=time_step, axis=0)
    # windows: (4901, 3, 100) - window ending at each sample.
    # We want the 100 samples BEFORE each output point,
    # so drop the last window. Transpose to (4900, 100, 3)
    # so each row flattens sample-by-sample.
    x = windows[:-1].transpose(0, 2, 1).reshape(len(y), -1)  # 4900 x 300

    return np.ascontiguousarray(x), y
