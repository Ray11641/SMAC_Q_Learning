"""
Foreword:

This library is written base on ray/rllib/policy/policy.py

Author: Raghu Yelugam
Date : 2020, 17 February

"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

from gym.spaces import Tuple, Discrete, Dict
import logging
import path
import sys
import gym

import matplotlib as mplot
import numpy as np
import cupy as cp
from SMAC_PD.classes import lstm_layers

import ipdb

class policy():
    """
    This is class is going to act as the policy function.

    """

    def __init__(self,observation_space, action_space,config):
        """
        Arguments
        :param observation_space: Observation space of the policy for the OpenAI gym type environment
        :param action_space: Action space of the policy for OpenAI gym type environment
        :param config: dictory containing policy specific data.
        """
        self.observation_space = observation_space
        self.action_space = action_space
        self.config = config #what should be included in policy config file?
        self.n_agents = n_Agents #len(obs_space.original_space.spaces)
        self.n_actions = n_Actions #action_space.spaces[0].n
        self.h_size = config["model"]["lstm_cell_size"]
        self.has_env_global_state = False
        self.has_action_mask = False #will be turned to true later in the code
        #self.device = Cupy requires a GPU.

    def compute_actions(self,obs_batch,state_batches = None, prev_action_batch = None, prev_reward_batch = None, episodes = None, explore = True):
        """
        Arguments
        :param obs_batch: Batch of obervations
        :param state_batches (list): List of RNN state input batches, if any.
        :prev_action_batch (np.array): An array providing previous actions for all the agents.
        :prev_reward_batch (np.array): An array giving the previous rewards for each agent.
        :param episodes: MultiAgentEpisode for each obs in obs_batch.
        :param explore (boolean): Whether to explore or not

        Returns
        :param actions (np.ndarray):
        :param state_outs (list): List of states for RNN
        """

    def compute_single_action(self,obs,state = None, prev_action = None, prev_reward = None, episodes = None, explore = True):
        """
        Arguments
        :param obs_batch: Batch of obervations
        :param state_batchs (list): List of RNN state input batches, if any.
        :prev_action (np.array): An array providing previous actions for all the agents.
        :prev_reward (np.array): An array giving the previous rewards for each agent.
        :param episodes: MultiAgentEpisode for each obs in obs_batch.
        :param explore (boolean): Whether to explore or not

        Returns
        :param actions (np.ndarray):
        :param state_outs (list): List of states for RNN
        """
        prev_action_batches = None
        prev_reward_batch = None
        episodes = None
        state_batch = None

        if prev_action is not None:
            prev_action_batch = [prev_action]
        if prev_reward is not None:
            prev_reward_batch = [prev_reward]
        if episode is not None:
            episodes = [episode]
        if state is not None:
            state_batch = [[s] for s in state]
