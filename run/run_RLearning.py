#This code is written to use R Learning as a method of choice to chose amongst several actions.

import logging
import numpy as np
import tensorflow as tf
import path
import sys

from smac.env import StarCraft2Env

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
