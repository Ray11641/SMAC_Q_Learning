from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

from gym.spaces import Tuple, Discrete, Dict
import logging
import path
import sys

import matplotlib as mplot
import numpy as np
import tensorflow as tf
from SMAC_PD.classes import Agent
from SMAC_PD.classes import Policy
from SMAC_PD.classes import QLearning_Policy
from SMAC_PD.classes import QLearning

import ipdb

class PD_Agent():

"""
    This code is meant to serve as a reinforcement learning agent based on Pris
    -oner's dilemma. We use mutiagent prisoner's dilemma for solving the problem
    . Each agent is trained using TD-Learning method, whilst using an LSTM. for
""""


    def __init__(self, model, target_model, num_agents, num_actions, gamma = 0.99, learning_parameters):
        """
        Arguments
        :param mosdel: should define the size of the model
        :param target_model: should define the size of the target model
        :param num_agents: This should specifiy the number of agents in the learning environment
        :param gamma: discount factor
        :param learning_parameters: these are set of parameters required for training the LSTM networks.
        """
        self.model = model
        self.target_model = target_model
        self.n_agents = num_agents
        self.n_actions = num_actions
        self.gamma = gamma
        self.learning_parameters = learning_parameters

    def forward(self,rewards,present_state,next_state,action_mask_present,action_mask_next,lambda):
        """
        Arguments
        :param rewards: should be an array of shape [B,T,n_Agents]
        :param present_state: should be an array of shape [B,T,n_Agents,S]
        :param next_state: should be an array of shape [B,T,n_Agents,S]
        :param actions: should be an array of shape [B,T, n_agents, n_actions]
        :param lambda: lambda value to be set for the training process
        :param action_mask_present: should be an array of shape [B,T, n_agents, n_actions]
        :param action_mask_next: should be an array of shape [B,T, n_agents, n_actions]
        """
        # need to define the code for the forward pass or the loss calculation
