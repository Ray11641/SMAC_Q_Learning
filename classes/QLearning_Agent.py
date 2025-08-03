"""
This file is written to implement Independent Qlearning for StarCraft Multi Agent Challenge.
"""
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

from gym.spaces import Tuple, Discrete, Dict
import logging
import path
import os
import sys
import gym

import matplotlib.pyplot as mplot
import numpy as np
import copy
import json

#Deep Learning Libraries
from chainer import cuda, Function, Variable, optimizers,serializers
from chainer import Chain
import chainer.functions as F
import chainer.links as L

from classes.Model import Model
from classes.QLearning_Policy import QLearningpolicy

from smac.env import StarCraft2Env
import numpy as np

#debugging tool
import ipdb
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--restart",
                help="Whether to restart from the previous checkpoint",
                default = False)
args = parser.parse_args()

#create the model saver and check point directories
pwd_address = os.path.abspath(os.getcwd())
address = {}
address["model"] = pwd_address +'/Model/'
address["checkpoint"] = address["model"] +'/CheckPoints/'
address["network"] = address["model"] + '/Network/'
if not os.path.exists(address["model"]):
    print('creating the saver location')
    os.makedirs(address["checkpoint"])
    os.makedirs(address["network"])

def main(address,resume):
    env = StarCraft2Env(map_name="8m")
    env_info = env.get_env_info()

    #observation related information
    obs_move_feats_size = env.get_obs_move_feats_size()
    obs_enemy_feats_size = env.get_obs_enemy_feats_size()[0]*env.get_obs_enemy_feats_size()[1]
    obs_ally_feats_size = env.get_obs_ally_feats_size()[0]*env.get_obs_ally_feats_size()[1]
    obs_own_feats_size =  env.get_obs_own_feats_size()
    observation_size = obs_move_feats_size + obs_enemy_feats_size + obs_ally_feats_size + obs_own_feats_size + 2

    #miscellaneous
    n_actions = env_info["n_actions"]
    n_agents = env_info["n_agents"]
    n_episodes = 10**6
    time = 0
    time_per_unit = [0]*n_agents
    reward = 0

    #environment constants for rewards
    reward_negative_scale =env.reward_negative_scale
    reward_death_value = env.reward_death_value
    reward_win = env.reward_win
    reward_defeat = env.reward_defeat

    #create the agents
    agents = []
    config={}
    config["n_actions"] = n_actions
    config["gamma"] = 0.99
    config["initial_exploration"] = 10000
    epsilon_initial = 0.90
    config["exploration_rate"] =epsilon_initial
    config["replay_size"] = 100
    config["target_update_frequency"] =1000
    config["learning_rate"] = 0.01
    config["alpha"] = 0.001
    config["momentum"] =None
    config["eps"] = 0.1
    config["buffer_size"] = 10000
    config["obs_size"] = observation_size
    hidden_size = [250,250,100]

    for agent_id in range(n_agents):
        #add the model
        name_model = "agent{}".format(agent_id)
        model = Model(observation_size,
                      n_actions,
                      hidden_size,
                      name_model).to_gpu()
        #add the target model
        name_target = "agent{}".format(agent_id)
        target_model = Model(observation_size,
                             n_actions,
                             hidden_size,
                             name_target).to_gpu()
        #add the agent
        agents.append(QLearningpolicy(model,
                                      target_model,
                                      config,
                                      name_model))

    #reward mplot
    eval_interval= 10
    reward_eval_interval = []
    reward_checkpoint = {}
    reward_checkpoint["episode"] = 0
    reward_checkpoint["score_register"] = []
    reward_checkpoint["time_register"] = []

    if resume:
        #resume from last saved checkpoint
        for agent_id in range(n_agents):
            add_network = address["network"] +"agent_{}.npz".format(agent_id)
            add_checkpoint = address["checkpoint"] +"agent_{}.json".format(agent_id)
            agents[agent_id].load(add_network,add_checkpoint)
        add_reward_chkpnt = address["checkpoint"] + "reward_checkpoint.json"
        with open(add_reward_chkpnt) as f:
            reward_checkpoint = json.load(f)
            print(reward_checkpoint)

    state_previous = [None]*n_agents
    state_previous_prime = [None]*n_agents

    """
    now agents are ready for training
    """
    for current_episode in range(reward_checkpoint["episode"],n_episodes):
        env.reset()
        episode_start = True
        terminated = False
        episode_reward = 0
        obs_previous = [np.zeros(observation_size,dtype = np.float32) for iter in range(n_agents)]
        actions_previous = [0]*n_agents
        reward_previous = [0]*n_agents
        reward_current = [0]*n_agents
        average_reward = reward/n_agents
        unit_death_flag = [False]*n_agents
        unit_terminated = [False]*n_agents
        while not terminated:
            time +=1
            #this observation consists of information pertinent to all the agents
            obs = env.get_obs()
            LSTM_states = []
            actions = []             #will be used for replay
            obs_current = []         #will be used for replay
            average_reward = np.sum(np.array(reward_previous))
            for agent_id in range(n_agents):
                #get the observation
                """
                    Need to use a termination condition if the agent is terminated
                """
                obs_current_agent = np.concatenate(
                                    (obs[agent_id],
                                    np.array([average_reward, reward_previous[agent_id]])
                                    )).reshape(1,observation_size).astype(np.float32)
                obs_current.append(obs_current_agent)
                #get available actions for the current agent
                avail_actions = env.get_avail_agent_actions(agent_id)
                [action_current_agent,state_current_agent] = agents[agent_id].compute_action(obs_current_agent,
                                                                                avail_actions,
                                                                                state_previous[agent_id],
                                                                                True)
                actions.append(action_current_agent)
                LSTM_states.append(state_current_agent)

            # update the step
            reward_game, terminated, _ = env.step(actions)
            episode_reward += reward_game
            #compute the rewards
            delta_enemy = 0
            delta_ally = [0]*n_agents
            n_units_alive = 0
            for e_id, e_unit in env.enemies.items():
                prev_health = (
                            env.previous_enemy_units[e_id].health
                            + env.previous_enemy_units[e_id].shield
                            )
                if e_unit.health == 0 and env.previous_enemy_units[e_id].health > 0:
                    #the unit died recently
                    delta_enemy += (reward_death_value + prev_health)
                elif e_unit.health>0:
                    #enemy is till alive!
                    delta_enemy += prev_health - (e_unit.health + e_unit.shield)

            for al_id, al_unit in env.agents.items():
                prev_health = (env.previous_ally_units[al_id].health +
                                env.previous_ally_units[al_id].shield)
                if al_unit.health==0 and env.previous_ally_units[al_id].health >0 :
                    #unit died recently
                    delta_ally[al_id] = reward_negative_scale*(reward_death_value + prev_health)
                    unit_death_flag[al_id] = True
                    n_units_alive+=1
                    time_per_unit[al_id] +=1
                elif al_unit.health>0:
                    #unit is alive
                    delta_ally[al_id] = reward_negative_scale*(
                                            prev_health - al_unit.health - al_unit.shield )
                    n_units_alive+=1
                    time_per_unit[al_id] +=1
                    #this is to set no reward to the unit
                else:
                    #unit is long dead and should be terminated
                    unit_terminated[a_id] = True
            #compute the complete reward
            for a_id in range(n_agents):
                #assign rewards for all the units that are alive
                if not unit_terminated[a_id]:
                    reward_current[a_id] = - delta_ally[a_id] + (delta_enemy/n_units_alive)
            #Accumulate experience
            if not episode_start:
                print("accumulating experience")
                for a_id in range(n_agents):
                    if unit_death_flag[a_id] and not unit_terminated[a_id]:
                        #if unit is dead this is its terminal state
                        agents[a_id].accumulate_experience(
                                    time_per_unit[a_id],
                                    obs_previous[a_id],
                                    state_previous[a_id],
                                    actions_previous[a_id],
                                    reward_previous[a_id],
                                    obs_current[a_id],
                                    state_previous_prime[a_id],
                                    True
                                    )
                    else:
                        #unit is not dead
                        agents[a_id].accumulate_experience(
                                    time_per_unit[a_id],
                                    obs_previous[a_id],
                                    state_previous[a_id],
                                    actions_previous[a_id],
                                    reward_previous[a_id],
                                    obs_current[a_id],
                                    state_previous_prime[a_id],
                                    False
                                    )
            # Present changes to past
            reward_previous = reward_current
            obs_previous = obs_current
            state_previous = state_previous_prime
            actions_previous = actions
            state_previous_prime = LSTM_states
            LSTM_states= [None]*n_agents
            if episode_start:
                episode_start = False
            #Trian the agents
            if time%100==0:
                print("training the agents")
                for a_id in range(n_agents):
                    agents[a_id].learn(time_per_unit[a_id])
            if time%1000==0:
                print("saving the Agents")
                add_reward_chkpnt = address["checkpoint"] + "reward_checkpoint.json"
                with open(add_reward_chkpnt, 'w') as json_file:
                    json.dump(reward_checkpoint, json_file)

                for a_id in range(n_agents):
                    add_network = address["network"] +"agent_{}.npz".format(a_id)
                    add_checkpoint = address["checkpoint"] +"agent_{}.json".format(a_id)
                    agents[a_id].save(add_network,add_checkpoint)

        print("Total reward in episode {} = {}".format(current_episode+1, episode_reward))
        reward_eval_interval.append(episode_reward)
        #Reduce the exploration rate
        if (current_episode+1)%(n_episodes/100)==0:
            for agent_id in range(n_agents):
                if agents[agent_id].config["exploration_rate"]>0.05:
                    agents[agent_id].config["exploration_rate"] -= (epsilon_initial*
                                                            (current_episode/
                                                             n_episodes))

        if np.mod(current_episode,eval_interval)==0:
            average_reward = np.mean(np.array(reward_eval_interval))
            reward_checkpoint["score_register"].append(average_reward)
            reward_checkpoint["time_register"].append(current_episode)
            reward_checkpoint["episode"] = current_episode
            reward_eval_interval = []
            #generate the plot
            """
            mplot.clf()
            mplot.plot(reward_checkpoint["time_register"],reward_checkpoint["score_register"])
            mplot.legend(["Average Total Score"])
            mplot.savefig(address["model"]+"Average_Total_Score_Plot.png")
            mplot.draw()
            mplot.pause(0.001)
            """
    env.close()


if __name__ == "__main__":
    main(address,args.restart)
