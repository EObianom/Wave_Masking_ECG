# -*- coding: utf-8 -*-
"""
Created on Thu Oct 17 12:17:38 2024

@author: eno3
"""

from pathlib import Path
import numpy as np
from scipy import stats
import itertools, statistics
import matplotlib.pyplot as plt
import seaborn as sns
import csv

# monitor = [0, 2, 4] #wmlr
# monitor = [1, 4] #wmlr vs psclr
# monitor = [3, 4] #wmlr vs hbrid
## importing the dataset
# Specify the directory path
path = "C:/Users/eno3/OneDrive - University of Leicester/Personal Work/27. ECG Reconstruction Extension/Linear Best Method"
directory = Path(path)

# List all files and subdirectories in the specified directory
files = [entry.name for entry in directory.iterdir()]
files = [csv for csv in files if csv.startswith('Test_results')]

# Loop through each file name
results_dict = {}
average_list = []
std_dev_list = []
for file_name in files:
    # Load the CSV file into a NumPy array
    # You can use loadtxt or genfromtxt depending on your data
    data_array = np.loadtxt(file_name, delimiter=',')
    # Store the array in the dictionary with the base file name as the key
    results_dict[file_name[17:-4]] = data_array
    
    transposed_data = list(zip(*data_array))
    # Calculate average and std for each column
    average_list.append([sum(column) / len(column) for column in transposed_data])
    std_dev_list.append([statistics.stdev(column) for column in transposed_data])
average_list = np.array(average_list)
std_dev_list = np.array(std_dev_list)
    
# Dictionary to store arrays
tstat_dict = {}
pvalue_dict = {}
leads = ['V1', 'V2', 'V4', 'V5', 'V6']
to_start = 5 # 0 for correlation and 5 for rmse
my_list = np.linspace(0, len(results_dict) - 1, len(results_dict), dtype=int)
combinations = list(itertools.combinations(my_list, 2)) # Generate combinations of length 2
keys_list = list(results_dict.keys())
keys_aug = ['zero', 'base', 'sigmoid', 'psclr', 'wmlr_psclr']
keys_aug2 = ['Zero-\npadding', 'Baseline-\npadding', 'Sigmoid-\npadding', 'TD', 'Hybrid']

for leadnum, leadname in enumerate(leads):
    tstat_dict[leadname] = [[0 for _ in my_list] for _ in  my_list]
    pvalue_dict[leadname] = [[0 for _ in my_list] for _ in  my_list]
    for combo in combinations:
        signal1 = results_dict[keys_aug[combo[0]]][:,leadnum+to_start]
        signal2 = results_dict[keys_aug[combo[1]]][:,leadnum+to_start]
        t_stat, p_value = stats.ttest_rel(signal1, signal2)
        tstat_dict[leadname][combo[0]][combo[1]] = t_stat
        if p_value > 0.005:
            p_value = False
        else:
            p_value = True
        pvalue_dict[leadname][combo[0]][combo[1]] = p_value
    
    val = np.array(pvalue_dict[leadname])
    val = val.T
            
    # Create a mask for only the lower triangle, excluding the diagonal
    mask = np.triu(np.ones_like(val, dtype=bool), k=1)
    
    # Plot the matrix with Seaborn and masking
    plt.figure(figsize=(24, 18))
    val_bool = val.astype(bool)
    val_str = np.where(val_bool, "True", "False")
    sns.heatmap(val_bool, annot=val_str, fmt="s", cmap="Blues", mask=mask, 
                xticklabels=keys_aug2, yticklabels=keys_aug2, 
                cbar=False, linewidths=0, linecolor='gray', 
                annot_kws={"size": 30})
    
    # Customize the plot
    plt.xticks(rotation=45,fontsize=30)
    plt.yticks(rotation=45,fontsize=30)
    plt.title(f"T-test for {leadname}")
    plt.xlabel('')
    plt.ylabel('')
    plt.show()

print(keys_list)
print(average_list[:, to_start:to_start+5].T)
print(std_dev_list[:, to_start:to_start+5].T)

# Save the averagers
with open('1.Averages.csv', mode='w', newline='') as file:
    writer = csv.writer(file)
    # Write all rows from the list
    writer.writerows(average_list[:, to_start:to_start+5].T)
    
# Save the std
with open('2.Std.csv', mode='w', newline='') as file:
    writer = csv.writer(file)
    # Write all rows from the list
    writer.writerows(std_dev_list[:, to_start:to_start+5].T)
    