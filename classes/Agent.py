"""
This is going to be the individual agent that learns to play the game

The pd_agent.py needs it as a dependency

"""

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

from SMAC_PD.classes import Policy
from SMAC_PD.classes import QLearning_Policy
from SMAC_PD.classes import QLearning


class Agent():

    """
        This class is going to define individual agents
    """
