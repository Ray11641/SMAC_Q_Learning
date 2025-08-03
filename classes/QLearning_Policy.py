"""
Foreword:
Author: Raghu Yelugam
Date : 2020 March 25

"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse

from gym.spaces import Tuple, Discrete, Dict
import logging
import path
import os
import sys
import gym
import copy
import json

import matplotlib as mplot
import numpy as np

#Deep Learning Libraries
from chainer import cuda, Function, Variable, optimizers,serializers
from chainer import Chain
import chainer.functions as F
import chainer.links as L

from classes import Model

#debugging tool
import ipdb

class QLearningpolicy():
    """
    This is class is going to act as the policy function.

    """

    def __init__(self,
                model,
                target_model,
                config,
                name):
        """
        Arguments
        :param model: The model to trained using Q-Learning
        :param target_model: The target-model for training using Q-Learning, should be a copy of the model
        :param config: dictionary containing policy specific data.
            |config should contain the following information:
            | :param "gamma": discount factor
            | :param "initial_exploration": Initial exploration length
            | :param "exploration_rate": Exploration rate
            | :param "replay_size": size of replay buffer
            | :param "target_update_frequency": Update frequency of the target model
            | :param "learning_rate": Learning rate for the updater
            | :param "alpha": For gradient update methods like Adam
            | :param "momentum": Momentum
            | :param "eps": Infinitesimal value for parameter stability
            | :param "buffer_size": Length of history buffer
            | :param "obs_size": Dimension of a single observation
        :param name: name for the agent
        """
        print('Intialising the Q Learning using {} neural network'.format(model.name))
        self.model = model
        self.target_model = target_model
        self.step =0            #number of times the DQN has been updated
        self.config = config    #what should be included in policy config file?
        self.has_env_global_state = False
        self.has_action_mask = False    #will be turned to true later in the code
        #self.device = Cupy requires a GPU.
        self.buffer_size = config["buffer_size"]
        self.n_actions = config["n_actions"]
        self.name = name
        print("Initialising the optimiser")
        #adjust these later accordingly
        self.optimiser = optimizers.Adam(alpha=config["alpha"],
                                         beta1=0.9,
                                         beta2=0.999,
                                         eps=config["eps"],
                                         eta=1.0,
                                         weight_decay_rate=0,
                                         amsgrad=False,
                                         adabound=False,
                                         final_lr=config["learning_rate"],
                                         gamma=0.001)
        self.optimiser.setup(self.model)

        # History data (list) = [obs, states_prev,action,reward,obs_next,states_target,episode_end]
        self.replay_buffer = [np.zeros((self.buffer_size,self.config["obs_size"]),dtype=np.float32),
                              [],
                              np.zeros((self.buffer_size,1),dtype=np.int32),
                              np.zeros((self.buffer_size,1),dtype=np.float32),
                              np.zeros((config["buffer_size"],self.config["obs_size"]),dtype=np.float32),
                             [],
                             np.zeros((self.buffer_size,1),dtype=np.bool)]


    def compute_action(self,obs, avail_actions, prev_state= None, explore = True):
        """
        Arguments
        :param obs_batch: Batch of obervations expected to be a list of np-arrays
        :param state_batches (list): List of list of LSTM c_prev, h_prev state batches, if any, corresponding to the given state
        :param explore (boolean): Whether to explore or not

        Returns
        :param actions (list): List of np-array
        """
        avail_actions = np.array(avail_actions)
        action = None
        if prev_state is not None:
            self.model.set_state(prev_state[0],prev_state[1])

        qValues = self.model.forward(Variable(cuda.to_gpu(obs)))
        qValues = qValues.data.get()[0]       #this line might need to be edited later
        #ipdb.set_trace()
        if explore:
            if np.random.rand()<self.config["exploration_rate"]:
                action = np.random.choice(np.where(avail_actions>0)[0],1)
            else:
                if avail_actions[0]==1:
                    action = np.array([0],dtype=np.int8)
                else:
                    selection = np.where(avail_actions>0)[0]
                    action = np.asarray(selection[np.argmax( qValues[selection])])
        else:
            selection = np.where(avail_actions>0)[0]
            action = np.asarray(selection[np.argmax( qValues[selection])])

        state = self.model.get_state()
        return [action,state]

    def get_loss(self,
                 obs,
                 prev_state,
                 obs_prime,
                 action,
                 reward,
                 prev_state_target,
                 episode_end = False):
        """
        Arguments
        :param obs (np.array): List of observations (np-array)
        :param prev_state(list): List of list of LSTM c_prev, h_prev states, if any, corresponding to the given state
        :param obs_prime (np.array): List of next observations (np-array)
        :param action (np.array): List of actions chosen at the corresponding state
        :param reward (np.array): List of rewards received during the transition from the current obs to obs_prime
        :param prev_state_target(list): List of list of LSTM c_prev, h_prev states, if any, corresponding to the given state for target network
        :param episode_end (np.array): Boolean list, set true if it the end of the episode

        Returns
        :param loss: loss
        """
        loss = 0
        for iter in range(self.config["replay_size"]):

            if prev_state[iter] is not None:
                state = prev_state[iter]
                self.model.set_state(state[0],state[1])
            if prev_state_target[iter] is not None:
                state_target = prev_state_target[iter]
                self.target_model.set_state(state_target[0],state_target[1])

            state = Variable(cuda.to_gpu(obs[iter]))
            state_prime = Variable(cuda.to_gpu(obs_prime[iter]))
            qValue = self.model.forward(state)       #get the Q value for the current state
            target = qValue.data.get()
            if episode_end[iter] is True:
                target[0,action[iter]] = reward[iter]
            else:
                qValue_target_prime = self.target_model.forward(state_prime)
                max_qValue_target_prime = np.max(qValue_target_prime.data.get())
                target[0,action[iter]] = reward[iter] + self.config["gamma"]*max_qValue_target_prime

            loss += F.mean_squared_error(Variable(cuda.to_gpu(target)),qValue)

        loss = loss/self.config["replay_size"]
        return loss

    def accumulate_experience(self,
                              time,
                              obs,
                              prev_state,
                              action,
                              reward,
                              obs_prime,
                              prev_state_target_prime,
                              episode_end=False):
        """
        Arguments
        :param time: current time step
        :param obs (np.array): List of observations (np-array)
        :param prev_state(list): List of list of LSTM c_prev, h_prev states, if any, corresponding to the given state
        :param obs_prime (np.array): List of next observations (np-array)
        :param action (np.array): List of actions chosen at the corresponding state
        :param reward (np.array): List of rewards received during the transition from the current obs to obs_prime
        :param prev_state_target(list): List of list of LSTM c_prev, h_prev states, if any, corresponding to the given state for target network
        :param episode_end (np.array): Boolean list, set true if it the end of the episode
        """

        location = time%self.config["buffer_size"]
        self.replay_buffer[0][location] = np.copy(obs)
        self.replay_buffer[1].append(prev_state)
        self.replay_buffer[2][location] = action
        self.replay_buffer[3][location] = reward
        self.replay_buffer[4][location] = np.copy(obs_prime)
        self.replay_buffer[5].append(prev_state_target_prime)
        self.replay_buffer[6][location] = episode_end


    def experience_replay(self,time):
        """
        Arguments
        :param time: current time step
        """

        if self.config["initial_exploration"]<time:
            print("Training the agent - {}".format(self.name))
            if time<self.config["buffer_size"]:
                replay_index = np.random.randint(0,time,(self.config["replay_size"],1))
            else:
                replay_index = np.random.randint(0,self.config["buffer_size"],(self.config["replay_size"],1))

            obs = np.copy(self.replay_buffer[0][replay_index])
            prev_state = []
            prev_state_prime = []
            for iter, value in enumerate(replay_index):
                prev_state.append(self.replay_buffer[1][iter])
                prev_state_prime.append(self.replay_buffer[5][iter])
            actions = np.copy(self.replay_buffer[2][replay_index])
            rewards = np.copy(self.replay_buffer[3][replay_index])
            obs_prime = np.copy(self.replay_buffer[4][replay_index])
            episode_end = np.copy(self.replay_buffer[6][replay_index])

            #train the network
            self.model.cleargrads()
            loss = self.get_loss(obs, prev_state, obs_prime, actions, rewards, prev_state_prime, episode_end)
            loss.backward()
            self.optimiser.update()
        else:
            print("Saving experience for the agent - {}".format(self.name))

    def target_update(self):
        """
        To update the target model
        """
        if np.mod(self.step,self.config["target_update_frequency"])==0:
            self.target_model = copy.deepcopy(self.model)

    def learn(self,time):
        """
        To learn from at a given instance of time
        Arguments
        :param time: current time step
        """
        self.experience_replay(time)
        self.target_update()
        self.step +=1

    def save(self,address_model,address_checkpoint):
        """
        Save the network and agent checkpoint
        :param address_model: address for saving the model parameters
        :param address_checkpoint: address for saving the model check point information
            |Checkpoint is saved as a pickled dictionary, which includes:
            |:param time: current time parameters
            |:agent config: self.config
        """
        print("saving the network")
        serializers.save_npz(address_model, self.model)
        with open(address_checkpoint, 'w') as json_file:
            json.dump(self.config, json_file)


    def load(self,address_model,address_checkpoint):
        """
        Load the saved network and agent previous checkpoint
        :param address_model: address for saving the model parameters
        :param address_checkpoint: address for saving the model check point information
            |Checkpoint is saved as a pickled dictionary, which includes:
            |:param time: current time parameters
            |:agent config: self.config
        """
        print("loading form the saved model")
        serializers.load_npz(address_model,self.model)
        serializers.load_npz(address_model,self.target_model)
        with open(address_checkpoint) as f:
            self.config = json.load(f)

""" you have reached the end of file """
