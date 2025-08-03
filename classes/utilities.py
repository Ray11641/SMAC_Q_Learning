import pickle
import os
import urllib.request
from math import sqrt, ceil
import numpy as np
import cupy as cp

#This one is for Recurrent Neural Network
def _create_sequences(data,history_size,start_index,end_index):
    """
    :param data: a list or an array with the first dimension as index dimension
    :param history_size: defines the size of input fed to the Recurrent Neural Network
    :param start_index: starting location for creating sequences
    :param end_index: last instance to be considered for creating sequences
    """
    data_length =  len(data)
    out_data = []
    
    if data_length < start_index:
        return out_data
    elif data_length < history_size:
        return out_data
    elif end_index is None:
        end_index = len(data)
    
    if start_index is None:
        start_index = history_size
    #create sequential data
    for i in range(start_index,end_index):
        indices = range(i - history_size,i)
        out_data.append( np.reshape(data[indices],(history,1)))
        
    return np.array(out_data)
    
    
    
    
    