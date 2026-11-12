import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt
import matplotlib.animation as ani
import networkx as nx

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
    
def loadPowerGrid(edgelist, nodelist):
    powerEdges = pd.read_csv(edgelist)
    powerNodes = pd.read_csv(nodelist).set_index("id")
    PG = nx.from_pandas_edgelist(powerEdges, source="source", target="target", edge_attr=True)
    
    nodes = [n for n in PG.nodes]
    listofType = list(powerNodes["type"])
    combinedList = dict(zip(nodes, listofType))
    nx.set_node_attributes(PG, combinedList, "Type")

    return PG
    
def calculateNodePower(PG, attributeTable):
    """
    Calculate supply and demand for every node in the graph.
    """

    nodePower = {}

    # Check every node in the graph
    for node in PG.nodes:

        # Get the node type
        nodeType = PG.nodes[node]["Type"]

        # Look up supply and demand values
        # Returns 0 if the type is not found
        supply = attributeTable.at[nodeType, 'baseSupply']
        demand = attributeTable.at[nodeType, 'baseDemand']

        # Store results for this node
        nodePower[node] = {
            "type": nodeType,
            "supply": float(supply),
            "demand": float(demand),
        }

    return nodePower
    
def calculateFlow(PG, attributeTable):
    """
    Calculate total grid supply
    and total grid demand.
    """

    totalSupply = 0
    totalDemand = 0

    # Add up values from every node
    for node in PG.nodes:

        nodeType = PG.nodes[node]["Type"]

        totalSupply += float(attributeTable.at[nodeType, 'baseSupply'])
        totalDemand += float(attributeTable.at[nodeType, 'baseDemand'])

    return totalSupply, totalDemand
    
def nextWeatherState(currState):
    MKWeather = pd.read_csv("weatherData/markov_chains/markov_chain_weather.csv", index_col=0)
    currRow = MKWeather.loc[currState].to_list()

    nextState = np.random.choice(len(currRow), p=currRow)

    return MKWeather.keys()[nextState]