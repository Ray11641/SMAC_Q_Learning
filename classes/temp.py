"""
Things yet to be done for the training
[1] :done: loading from  a check point
[2] :done: Reduce the exploration rate
[3] :done: Register the collected rewards to produce a graph
[4] :done: Save the current episode, and other register information

####################################
Checks to be done
[1] Check if the weights are getting saved
[2] Check if the weights are getting loaded if they are needed to be loaded

"""

import os
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--restart",
                help="Whether to restart from the previous checkpoint",
                default = False)
args = parser.parse_args()
if args.restart:
    print("Its working baby")
else:
    print("you fucked up mate")
