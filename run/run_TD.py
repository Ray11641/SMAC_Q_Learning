#Import the libraries
from __future__ import division
import os
import pickle
import copy
import argparse
import sys
import logging

#Import data processing and visulisation libraries
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt


#Learning libraries
import chainer as C
from chainer import Functions as F
from chainer import Links as L
from chainer.training import extensions as E
from chainer import optimizers
from chainer import serializers   #this is for saving
from chainer.cuda import to_gpu
from chainer.cuda import to_cpu

#Hardware acceleration libraries
#import cupy as cp

#Import the environment
import pysc2
from smac.env import StarCraft2Env

#Import the debugger
import ipdb

#Import internal libraries



#Define the argument parser 
parser = argparse.ArgumentParser(description="Running Independent Q 
                                  Learning Run file with 3 hidden LSTM layers.")
parser.add_argument('--hiddensize','-h',type=int, nargs='+',
                    default = [300,300,300],
                    help='Number of LSTM units in each layer of 3 hidden layers')
parser.add_argument('--batchsize', '-b', type=int, default=20,
                    help='Number of examples in each mini-batch')
parser.add_argument('--epoch', '-e', type=int, default=10,
                    help='Number of sweeps over the dataset to train')
parser.add_argument('--device', '-d', type=str, default='-1',
                    help='Device specifier. Either ChainerX device '
                    'specifier or an integer. If non-negative integer, '
                    'CuPy arrays with specified device id are used. If '
                    'negative integer, NumPy arrays are used')
parser.add_argument('--out', '-o', default='result',
                    help='Directory to output the result')
parser.add_argument('--resume', '-r', type=str,
                    help='Resume the training from snapshot')
parser.set_defaults(test=False)
parser.add_argument('--model', '-m', default='model.npz',
                    help='Model file name to serialize')
parser.add_argument('--learningrate','-lr',type=float, default='0.01',
                    help='Learning rate for the neural network')
                                  
                    
# Create a log file for holding the log 
logging.basicConfig(filename = 'run_td.log', filemode='w', format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s')

def main():
    env = StarCraft2Env(map_name="8m")
    env_info = env.get_env_info()
    n_actions = env_info["n_actions"]
    n_agents = env_infor["n_agents"]
    n_episodes = 10 #needs to be decided

    for e in range(n_episodes):
        env.reset()
        terminated = False
        episode_reward = 0
        while not terminated:
            obs = env.get_obs()
            state = env.get_state()
            actions =[]
            """
            This is where we need to include our code for the agents
            """
            #
        #
    #
    env.close
