import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt
import matplotlib.animation as ani
import networkx as nx
import weatherGen
import numexpr as ne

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
    for col in powerNodes:
        listofType = list(powerNodes[col])
        combinedList = dict(zip(nodes, listofType))
        nx.set_node_attributes(PG, combinedList, col)

    return PG
    
def calculateNodePower(PG, attributeTable, ambientMultiplierTable, weatherMultiplierTable, temp, wind, currState):
    """
    Calculate supply and demand for every node in the graph.
    """

    nodePower = {}

    # Check every node in the graph
    for node in PG.nodes:

        # Get the node type
        nodeType = PG.nodes[node]["type"]

        # Look up supply and demand values
        # Returns 0 if the type is not found
        if PG.nodes[node]["status"] == "online":
            if nodeType in ['solar','wind','hydroelectric','nuclear','thermal']:
                supply = attributeTable.at[nodeType, 'baseSupply'] * ne.evaluate(ambientMultiplierTable.at[nodeType, 'temp']) * ne.evaluate(ambientMultiplierTable.at[nodeType, 'wind']) * weatherMultiplierTable.at[nodeType, currState]
                demand = attributeTable.at[nodeType, 'baseDemand'] * ne.evaluate(ambientMultiplierTable.at[nodeType, 'temp']) * ne.evaluate(ambientMultiplierTable.at[nodeType, 'wind']) * weatherMultiplierTable.at[nodeType, currState]
            else:
                supply = attributeTable.at[nodeType, 'baseSupply']
                demand = attributeTable.at[nodeType, 'baseDemand']
        else:
            supply, demand = 0

        # Store results for this node
        nodePower[node] = {
            "type": nodeType,
            "supply": float(supply),
            "demand": float(demand),
        }
        
    nodePower = pd.DataFrame.from_dict(nodePower, orient='index')

    return nodePower
    
def nextWeatherState(currState, temperature):
    MKWeather = pd.read_csv("markov_chains/markov_chain_weather.csv", index_col=0)
    currRow = MKWeather.loc[currState].to_list()

    nextStateIndex = np.random.choice(len(currRow), p=currRow)
    nextState = MKWeather.keys()[nextStateIndex]

    if (nextState == "Snowing" and temperature > 10): return "Raining"

    return nextState

def nextAvgWindSpeed(currAvgSpeed):
    MKWind = pd.read_csv("markov_chains/markov_chain_wind.csv", index_col=0)
    currWindCateg = weatherGen.getWindCateg(currAvgSpeed)
    currRow = MKWind.loc[currWindCateg].to_list()

    nextWindCategIndex = np.random.choice(len(currRow), p=currRow)
    nextWindCateg = weatherGen.windCategoriesList[nextWindCategIndex]
    print("next: " + nextWindCateg)

    if (nextWindCateg == "Calm"): return random.uniform(0, 1)

    categBeforeNewCateg = weatherGen.windCategoriesList[weatherGen.windCategoriesList.index(nextWindCateg) - 1]

    return np.round(random.uniform(weatherGen.windCategories[categBeforeNewCateg] + 1, weatherGen.windCategories[nextWindCateg]), 2)

# Initializes the markov chains for the climate at a certain zipcode in the US during a given time period in the yyyy-mm-dd format.
def initializeWeatherClimate(zipCode, startDate, endDate):
    weatherGen.genMKChain_Weather(zipCode, startDate, endDate)
    weatherGen.genMKChain_Wind(zipCode, startDate, endDate)
    
def blackout(PG, importance):
	rankedList = []
	
	for i in importance:
		nodeList = [n for n, attr in PG.nodes(data=True) if attr.get("type") == i and attr.get("status") == "online"]
		rankedList.extend(rng.shuffle(nodelist))
	
	PG.nodes[rankedList[0]]['status'] = "offline"