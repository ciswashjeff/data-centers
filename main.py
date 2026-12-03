import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt
import matplotlib.animation as ani
import networkx as nx
import functions as func
import numexpr as ne
import gui
#import powerNetGenerator as png
import waterPollutionSim as wps
#import airPollutionSim as aps
#import heatPollutionSim as hps

"""
INITIALIZATION
"""

#Empty array for the overall system state
state = []

#Add a list to track number of living cells per step
#records = {}

#Power edge types
edgeType = {"ehv":[], "hv":[], "p":[]}

# load in EnviroGrid
state = func.loadInitialState("EnviroGrid samples/Washington County 125/suburban&urban/0_3_mile_A_minus1_flipped.csv")
size = len(state)

#Initialize EnviroGrid records dictionary values
#for row in range(size):
    #for column in range(size):
        #records[(row, column)] = []

# Read in PowerGrid nodelist/edgelist and attribute table
PG = func.loadPowerGrid(
    "generated_edgelist.csv",
    "generated_nodelist.csv"
)
attributeTable = pd.read_csv("sample-data/attributeTable.tsv", sep='\t').set_index('nodeType')
edgeAttributeTable = pd.read_csv("sample-data/edgeAttributeTable.tsv", sep='\t').set_index('edgeType')

ambientMultiplierTable = pd.read_csv("sample-data/ambientMultiplierTable.csv").set_index('type')
weatherMultiplierTable = pd.read_csv("sample-data/weatherMultiplierTable.csv").set_index('type')

# test outputs
print("HEREIBU")
print(PG)
print(list(PG.edges(data=True)))
print(list(PG.nodes(data=True)))


print(attributeTable)
print(edgeAttributeTable)
print(ambientMultiplierTable)
print(weatherMultiplierTable)

# Data loading function
'''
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
'''
"""
SIMULATION
"""

steps = 20
temp = 20
currState = "Clear"
currAvgSpeed = 5
importance = ['suburban', 'urban', 'datacenter']
supplyHistory = []   # total power supply at each step
weatherHistory = []  # weather state (currState) at each step
tempHistory = []  # temp at each step
generatorTestingHistory = []

# UPDATED: Pollution simulation inputs
powerHistory = []
windSpeedHistory = []
windDirHistory = []
currWindDir = "E"
# ADDED (GUI): one list per heat map type; entry [step] is a 2D array (same shape as `state`).
# Fill these with your simulation outputs, e.g. waterHeatMaps = calculateWaterHeatMaps(PG, powerInfo, steps)
airHeatMaps = []
heatHeatMaps = []
waterHeatMaps = []
aiTrainingHistory = []
func.initializeWeatherClimate('15301', '2024-01-01', '2025-01-01')

print(func.calculateNodePower(PG, attributeTable, ambientMultiplierTable, weatherMultiplierTable, temp, currAvgSpeed, currState))

for i in range(steps):
    temp = func.nextAvgTemp(temp)
    currState = func.nextWeatherState(currState, temp)
    currAvgSpeed = func.nextAvgWindSpeed(currAvgSpeed)
    powerInfo = func.calculateNodePower(PG, attributeTable, ambientMultiplierTable, weatherMultiplierTable, temp, currAvgSpeed, currState)

    # Calculate AI training demand.
    dailyAITraining = []
    totalAIDemand = 0

    for node in PG.nodes:
        trainingInfo = func.aitraining_default(PG, node, i)

        if trainingInfo is not None:
            dailyAITraining.append(trainingInfo)

            # Convert daily MWh to average watts over 24 hours.
            totalAIDemand += trainingInfo["energy_mwh"] * 1e6 / 24

    # Add AI demand to the power grid.
    powerInfo, unmetAIDemand = func.dispatchAIDemand(
        PG, powerInfo, totalAIDemand
    )

    aiTrainingHistory.append(dailyAITraining)

    nx.set_node_attributes(PG, "online", "status")
    if powerInfo['supply'].agg('sum') < powerInfo['demand'].agg('sum'):
        func.blackout(PG, importance)
        powerInfo = func.calculateNodePower(PG, attributeTable, ambientMultiplierTable, weatherMultiplierTable, temp, currAvgSpeed, currState)

    # Record direct backup-generator emissions for this day
    dailyGeneratorTests = []

    for node, data in PG.nodes(data=True):
        if data.get("type") == "datacenter":

            test = func.calculateGeneratorTestCO2(PG, node, i)

            if test is not None:
                dailyGeneratorTests.append(test)

    generatorTestingHistory.append(dailyGeneratorTests)
    supplyHistory.append(powerInfo['supply'].agg('sum'))
    weatherHistory.append(currState)
    tempHistory.append(temp)

    # UPDATED: Record post-blackout power and daily wind speed.
    powerHistory.append(powerInfo.copy())
    windSpeedHistory.append(currAvgSpeed)

    # UPDATED: Generate shared hourly wind directions using existing weather function.
    directions = []
    for hour in range(24):
        currWindDir = func.nextWindDir(currWindDir)
        directions.append(currWindDir)
    windDirHistory.append(directions)

# UPDATED: Daily mean CO2 mass (tonnes/cell), history[day][row][col].
airHeatMaps = func.runAirPollutionSim(
    PG, powerHistory, state, windSpeedHistory, windDirHistory
)

# UPDATED: Daily mean excess temperature (C), history[day][row][col].
heatHeatMaps = func.runHeatPollutionSim(
    PG, powerHistory, state, windSpeedHistory, windDirHistory, tempHistory
)

"""
Run the water pollution simulation (waterPollutionSim.py, same directory).

PG         power grid (networkx graph), as returned by func.loadPowerGrid
powerInfo  node -> power (MW), as returned by func.calculateNodePower
steps      number of days to simulate (one step = one day)

Returns waterHeatMaps: a list of `steps` 2D arrays of contaminant
concentration (mg/L), one per step.
"""
# FIXED: pass the grid main.py already loaded, so the water maps are guaranteed
# to have the same shape/orientation as the grid the GUI draws.
waterHeatMaps = wps.runWaterPollutionSim(PG, powerInfo, steps, grid=state)

# quick check that the maps contain something
_w = waterHeatMaps[-1]
print(f"[water] last day: {np.isfinite(_w).sum()} non-land cells, "
      f"max {np.nanmax(_w):.3g} mg/L, cells > 0: {(_w > 0).sum()}")


def runGUI():
    gui.run(state=state,
            airHeatMaps=airHeatMaps,      # CHANGED: replaces records=records
            heatHeatMaps=heatHeatMaps,
            waterHeatMaps=waterHeatMaps,
            PG=PG,
            attributeTable=attributeTable,
            edgeAttributeTable=edgeAttributeTable,
            supplyHistory=supplyHistory,
            weatherHistory=weatherHistory,
            temperature=temp)

runGUI()
