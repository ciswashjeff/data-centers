import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt
import matplotlib.animation as ani
import networkx as nx
import functions as func
import numexpr as ne
import gui 


"""
INITIALIZATION
"""

#Empty array for the overall system state
state = []

#Add a list to track number of living cells per step
records = {}

#Power edge types
edgeType = {"ehv":[], "hv":[], "p":[]}

# load in EnviroGrid
state = func.loadInitialState("EnviroGrid samples/Washington County 125/suburban&urban/0_3_mile_A_minus1_flipped.csv")
size = len(state)

#Initialize EnviroGrid records dictionary values
for row in range(size):
    for column in range(size):
        records[(row, column)] = []
        
# Read in PowerGrid nodelist/edgelist and attribute table
PG = func.loadPowerGrid('sample-data/sample_edgelist.csv', 'sample-data/sample_nodelist.csv')
attributeTable = pd.read_csv("sample-data/attributeTable.tsv", sep='\t').set_index('nodeType')
edgeAttributeTable = pd.read_csv("sample-data/edgeAttributeTable.tsv", sep='\t').set_index('edgeType')

ambientMultiplierTable = pd.read_csv("sample-data/ambientMultiplierTable.csv").set_index('type')
weatherMultiplierTable = pd.read_csv("sample-data/weatherMultiplierTable.csv").set_index('type')

# test outputs

print(PG)
print(list(PG.edges(data=True)))
print(list(PG.nodes(data=True)))


print(attributeTable)
print(edgeAttributeTable)
print(ambientMultiplierTable)
print(weatherMultiplierTable)

# Data loading function
def add_to_records(array, index):
    """
    Store each value of a 2D array in records under the cordinatekey (row, col) at 
    position of the index parameter in that key's list.
    """
    for (row, col), value in np.ndenumerate(array):
        lst = records.setdefault((row, col), [])
        # Pad the list with None if it's not long enough yet
        if len(lst) <= index:
            lst.extend([None] * (index + 1 - len(lst)))
        lst[index] = value
    return records

"""
SIMULATION
"""

steps = 10
temp = 25
currState = "Clear"
currAvgSpeed = 5
importance = ['suburban', 'urban', 'datacenter']
supplyHistory = []   # total power supply at each step
weatherHistory = []  # weather state (currState) at each step

func.initializeWeatherClimate('15301', '2024-01-01', '2025-01-01')

print(func.calculateNodePower(PG, attributeTable, ambientMultiplierTable, weatherMultiplierTable, temp, currAvgSpeed, currState))

for i in range(steps):
    currState = func.nextWeatherState(currState, temp)
    currAvgSpeed = func.nextAvgWindSpeed(currAvgSpeed)
    powerInfo = func.calculateNodePower(PG, attributeTable, ambientMultiplierTable, weatherMultiplierTable, temp, currAvgSpeed, currState)
    
    if powerInfo['supply'].agg('sum') < powerInfo['demand'].agg('sum'):
        func.blackout(PG, importance)
        func.calculateNodePower(PG, attributeTable, ambientMultiplierTable, weatherMultiplierTable, temp, currAvgSpeed, currState)
    
    supplyHistory.append(powerInfo['supply'].agg('sum'))
    weatherHistory.append(currState)

def runGUI():
    gui.run(state=state,
            records=records,
            PG=PG,
            attributeTable=attributeTable,
            edgeAttributeTable=edgeAttributeTable,
            supplyHistory=supplyHistory,
            weatherHistory=weatherHistory,
            temperature=temp)

runGUI()
