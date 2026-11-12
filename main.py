import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt
import matplotlib.animation as ani
import networkx as nx
import functions as func

"""
INITIALIZATION
"""

#Empty array for the overall system state
state = []

#Add a list to track number of living cells per step
records = {}

#Power edge types
edgeType = {"d":[], "t":[]}

# load in EnviroGrid
state = func.loadInitialState("sample-data/sample-EnviroGrid.csv")
size = len(state)

#Initialize EnviroGrid records dictionary values
for row in range(size):
    for column in range(size):
        records[(row, column)] = []
        
# Read in PowerGrid nodelist/edgelist and attribute table
PG = func.loadPowerGrid('sample-data/sample_edgelist.csv', 'sample-data/sample_nodelist.csv')
attributeTable = pd.read_csv("sample-data/attributeTable.csv", sep='\t').set_index('nodeType')

# test outputs
print(PG)
print(list(PG.edges(data=True)))
print(nx.get_node_attributes(PG, "Type"))

print(attributeTable)

powerInfo = func.calculateNodePower(PG, attributeTable)
print(powerInfo)
print(powerInfo['supply'].agg('sum') >= powerInfo['demand'].agg('sum'))

"""
SIMULATION
"""
"""
steps = 10
currState = "Clear"

for i in range(steps):
    currState = func.nextWeatherState(currState)
    powerInfo = func.calculateNodePower(PG, attributeTable)
    if powerInfo['supply'].agg('sum') < powerInfo['demand'].agg('sum'):
        func.resolveShortage(PG, powerInfo)

"""

