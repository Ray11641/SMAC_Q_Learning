"""
This file is going to implement a generic LSTM Neural Layer
Author: Raghu Yelugam
Date: 03 March 2020
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

from gym.spaces import Tuple, Discrete, Dict
import logging
import path
import os
import sys
import copy

# standard library
import numpy as np

#Learning libraries
import chainer as ch
from chainer import Function
from chainer import Link
import chainer.functions as F
import chainer.links as L
from chainer.training import extensions as E
from chainer import optimizers
from chainer import serializers   #this is for saving
from chainer.cuda import to_gpu
from chainer.cuda import to_cpu

#debugging tool
import ipdb

#The LSTM model used for most of the data computation
class Model(ch.Chain):
    """
    This is a generic LSTM Model that will be used throughout the experimentation
    """

    def __init__(self,
                 n_obs,
                 n_out,
                 hidden_size,
                 name):

        """
        :param n_obs: dimensionality of observations
        :param n_out: number of output units
        :param hidden_size: A list consisting number of neurons in each layer
        :param name:
        """
        super(Model,self).__init__()
        self.n_obs = n_obs
        self.n_out = n_out
        self.hidden_layers = hidden_size
        self.name = name
        #initialise the links
        with self.init_scope():
            self.layer1 = L.LSTM(self.n_obs,self.hidden_layers[0])
            self.layer2 = L.LSTM(self.hidden_layers[0],self.hidden_layers[1])
            self.layer3 = L.LSTM(self.hidden_layers[1],self.hidden_layers[2])
            self.out = L.Linear(self.hidden_layers[2],self.n_out)

        #initialise the parameters
        for param in self.params():
            param.array[...] = np.random.uniform(-0.1, 0.1, param.shape)
        #not sure of any extra steps to be added to the init

    def reset_state(self):
        """
        Reset the state of all the LSTM cells. Should be used at the beginning of the training.
        """
        self.layer1.reset_state()
        self.layer2.reset_state()
        self.layer3.reset_state()

    def forward(self,x):
        """
        For forward pass of the neural network
        """
        l1_out = self.layer1(x)
        l2_out = self.layer2(l1_out)
        l3_out = self.layer3(l2_out)
        out = self.out(l3_out)

        return out

    def get_state(self):
        """
        This should return the states of the individual LSTM layers of the network

        :param out_list: Consists of the list of states for the LSTM network
        """

        cell_state = []
        previous_out = []
        cell_state.append(self.layer1.c)
        cell_state.append(self.layer2.c)
        cell_state.append(self.layer3.c)
        previous_out.append(self.layer1.h)
        previous_out.append(self.layer2.h)
        previous_out.append(self.layer3.h)
        return [cell_state, previous_out]

    def set_state(self, c, h):
        """
        This function is going to set the state of the LSTM layers based on the previous states

        :param c: list of cell states recorded from input to output
        :parm h: list of cell previous outputs recorded from input to output
        """
        self.layer1.set_state(c[0],h[0])
        self.layer2.set_state(c[1],h[1])
        self.layer3.set_state(c[2],h[2])
