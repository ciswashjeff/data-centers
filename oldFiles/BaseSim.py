import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt
import matplotlib.animation as ani
import networkx as nx

#Empty array for the overall system state
state = []

#Add a list to track number of living cells per step
records = {}

#Power node types
nodeType = {"solar":[], "wind":[], "hydroelectric":[], "nuclear":[], "thermal":[],"datacenter":[],"tsubstation":[],"dsubstation":[],"urban":[],"suburban":[]}

#Power edge types
edgeType = {"d":[], "t":[]}

#Urban is 10000 or greater within a square mile (assume 10000)
#Suburban is between 1000 and 10000 within a square mile (assume 5000)
#Nature is less than 1000 within a square mile3

def loadInitialState(filename):
    state = []
    with open(filename) as f:
        for line in f:
            line = line.strip()
            if line == "":
                continue
            row = [int(v) for v in line.split(",")]
            state.append(row)
    return state

state = loadInitialState("EnviroGridSampler.csv")
size = len(state)

print(state)

#Initialize grid dictionary values
for row in range(size):
    for column in range(size):
        records[(row, column)] = []
    
print(records)

# Read in power csv
powerEdges = pd.read_csv('sample_edgelist.csv')
powerNodes = pd.read_csv('sample_nodelist.csv').set_index("id")
PG = nx.from_pandas_edgelist(powerEdges, source="source", target="target", edge_attr=True)

nx.draw(PG)
#plt.show()
print(list(PG.edges(data=True)))

nodes = [n for n in PG.nodes]
listofType = list(powerNodes["type"])
combinedList = dict(zip(nodes, listofType))
nx.set_node_attributes(PG, combinedList, "Type")

print(nx.get_node_attributes(PG, "Type"))
