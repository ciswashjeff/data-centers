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

# Create an empty list to hold the EnviroGrid state.
state = []

# Add a list to track the number of living cells per step.
# records = {}

# Dictionary used to organize the different types of power-grid edges.
# Each key represents an edge category, and its value stores the edges
# belonging to that category.
edgeType = {"ehv":[], "hv":[], "p":[]}

# Load the EnviroGrid from the CSV file.
# Each entry represents the state of one grid cell.
# The grid is used as the spatial foundation for the pollution simulations.
state = func.loadInitialState("EnviroGrid samples/Washington County 125/suburban&urban/0_3_mile_A_minus1_flipped.csv")

# Get the number of rows in the grid.
size = len(state)

# Initialize the EnviroGrid records dictionary values.
# This section is currently disabled.
# for row in range(size):
    # for column in range(size):
        # records[(row, column)] = []

# Load the power grid from its node and edge CSV files.
# PG is a NetworkX graph containing power plants, substations,
# data centers, and the connections between them.
PG = func.loadPowerGrid(
    "generated_edgelist.csv",
    "generated_nodelist.csv"
)

# Load the tables used to calculate power production and consumption.
# attributeTable contains the power-related characteristics of each node type.
attributeTable = pd.read_csv("sample-data/attributeTable.tsv", sep='\t').set_index('nodeType')

# edgeAttributeTable contains information about the different power-line types.
edgeAttributeTable = pd.read_csv("sample-data/edgeAttributeTable.tsv", sep='\t').set_index('edgeType')

# Load multipliers that adjust power calculations based on environmental
# conditions and weather.
ambientMultiplierTable = pd.read_csv("sample-data/ambientMultiplierTable.csv").set_index('type')
weatherMultiplierTable = pd.read_csv("sample-data/weatherMultiplierTable.csv").set_index('type')

# CHANGED: let the user place new data centers on the EnviroGrid before the simulation runs.
# The finalized data centers are added to PG and connected to their nearest distribution
# substation, so they are part of the power, AI-training, blackout and pollution calculations.
newDataCenters = gui.placeDataCenters(state, PG)
print(f"New data centers added: {len(newDataCenters)} {newDataCenters}")

# Print information about the loaded graph and data tables.
# These outputs are useful for checking that the files loaded correctly
# and that the graph contains the expected nodes, edges, and attributes.
print("HEREIBU")
print(PG)
print(list(PG.edges(data=True)))
print(list(PG.nodes(data=True)))

print(attributeTable)
print(edgeAttributeTable)
print(ambientMultiplierTable)
print(weatherMultiplierTable)

# Data loading function.
# This function is currently disabled.
'''
def add_to_records(array, index):
    """
    Store each value of a 2D array in records under the coordinate key
    (row, col) at the position of the index parameter in that key's list.
    """
    for (row, col), value in np.ndenumerate(array):
        lst = records.setdefault((row, col), [])

        # Pad the list with None if it is not long enough yet.
        if len(lst) <= index:
            lst.extend([None] * (index + 1 - len(lst)))

        lst[index] = value

    return records
'''

"""
SIMULATION
"""

# Number of daily simulation steps.
steps = 50

# Set the initial environmental conditions.
temp = 20
currState = "Clear"
currAvgSpeed = 5

# Node categories that can be selected for blackouts.
importance = ['suburban', 'urban', 'datacenter']

# Histories store the results of the simulation for each day.
supplyHistory = []   # Total power supply at each step.
weatherHistory = []  # Weather state (currState) at each step.
tempHistory = []     # Temperature at each step.

# CHANGED: status of every node at the end of each day ({node: "online"/"offline"}),
# so the GUI can show which nodes were offline on the selected day.
statusHistory = []

# Stores direct CO2 emissions from backup-generator testing at data centers.
# Each entry represents the generator tests that occurred on one day.
generatorTestingHistory = []

# Store the power and weather information needed by the pollution simulations.
powerHistory = []
windSpeedHistory = []
windDirHistory = []

# Set the initial wind direction.
currWindDir = "E"

# These lists store the pollution simulation outputs.
# Each entry is a 2D array representing the EnviroGrid for one simulation day.
airHeatMaps = []
heatHeatMaps = []
waterHeatMaps = []

# Stores the AI training activity and energy consumption at data centers.
aiTrainingHistory = []

# Initialize the weather model using the selected ZIP code and date range.
# This loads the climate information used by the weather Markov-chain functions.
func.initializeWeatherClimate('15301', '2024-01-01', '2025-01-01')

# Calculate and print the initial power supply and demand for the grid.
# This provides a starting check before the daily simulation begins.
print(func.calculateNodePower(
    PG,
    attributeTable,
    ambientMultiplierTable,
    weatherMultiplierTable,
    temp,
    currAvgSpeed,
    currState
))

# TEMPORARY FIX: Connect all disconnected components of the power grid.
# A connected component is a group of nodes that can reach one another
# through the existing edges.
#
# Directed graphs use weakly connected components because this check
# ignores edge direction. Undirected graphs use connected components.
if PG.is_directed():
    components = list(nx.weakly_connected_components(PG))
else:
    components = list(nx.connected_components(PG))

# Display the number of separate network components before connecting them.
print("Connected components before fix:", len(components))

if len(components) > 1:

    # Connect each component to the next one using one temporary edge.
    # This reduces the number of disconnected components until the graph
    # is connected.
    for i in range(len(components) - 1):

        # Select one node from each of two neighboring components.
        node_a = next(iter(components[i]))
        node_b = next(iter(components[i + 1]))

        # Add an edge between the selected nodes.
        # The temporary attribute identifies this as an artificial connection.
        PG.add_edge(
            node_a,
            node_b,
            temporary=True
        )

    # Display how many temporary connections were added.
    print("Temporary connections added:", len(components) - 1)

# Check whether the graph is now connected.
# For directed graphs, weak connectivity is checked.
print("Network connected:", nx.is_weakly_connected(PG)
      if PG.is_directed() else nx.is_connected(PG))

# Run the simulation once for each day.
for i in range(steps):

    # Update the environmental conditions for the current day.
    # These functions use the weather model to determine the next values.
    temp = func.nextAvgTemp(temp)
    currState = func.nextWeatherState(currState, temp)
    currAvgSpeed = func.nextAvgWindSpeed(currAvgSpeed)

    # Calculate the power supply and demand of every node.
    # The calculation accounts for node attributes, temperature,
    # wind speed, and the current weather state.
    powerInfo = func.calculateNodePower(
        PG,
        attributeTable,
        ambientMultiplierTable,
        weatherMultiplierTable,
        temp,
        currAvgSpeed,
        currState
    )

    # Calculate the additional electricity demand caused by AI training.
    # Each data center can have its own randomly generated training activity.
    dailyAITraining = []
    totalAIDemand = 0

    for node in PG.nodes:

        # Generate the AI training information for this node and day.
        # Returns None if the node does not qualify as a data center.
        trainingInfo = func.aitraining_default(PG, node, i)

        if trainingInfo is not None:
            dailyAITraining.append(trainingInfo)

            # Convert daily energy consumption from MWh into average watts.
            # MWh is multiplied by 1,000,000 to convert to kWh-equivalent
            # watt-hours, then divided by 24 hours to get average power.
            totalAIDemand += trainingInfo["energy_mwh"] * 1e6 / 24

    # Add the total AI training demand to the power grid.
    # The dispatch function attempts to supply this additional demand
    # using available generation capacity.
    powerInfo, unmetAIDemand = func.dispatchAIDemand(
        PG, powerInfo, totalAIDemand
    )

    # Save the AI training activity for this simulation day.
    aiTrainingHistory.append(dailyAITraining)

    # Reset all nodes to an online status before checking for blackouts.
    nx.set_node_attributes(PG, "online", "status")

    # Compare total power supply against total power demand.
    # If supply is insufficient, trigger a blackout and recalculate power.
    if powerInfo['supply'].agg('sum') < powerInfo['demand'].agg('sum'):

        # Select nodes for blackout based on the importance categories.
        func.blackout(PG, importance)

        # Recalculate power after the blackout has been applied.
        powerInfo = func.calculateNodePower(
            PG,
            attributeTable,
            ambientMultiplierTable,
            weatherMultiplierTable,
            temp,
            currAvgSpeed,
            currState
        )

    # Record direct backup-generator emissions for this day.
    # These emissions represent diesel generators running during
    # data-center testing, separate from emissions caused by grid electricity.
    dailyGeneratorTests = []

    for node, data in PG.nodes(data=True):

        # Only data-center nodes can have backup-generator tests.
        if data.get("type") == "datacenter":

            # Randomly determine whether this data center tests its generator.
            # If a test occurs, the function returns its emissions and test hour.
            test = func.calculateGeneratorTestCO2(PG, node, i)

            if test is not None:
                dailyGeneratorTests.append(test)

    # Save all backup-generator tests that occurred during this day.
    generatorTestingHistory.append(dailyGeneratorTests)

    # CHANGED: save every node's status for this day, after any blackout has been applied.
    # A copy is stored because the statuses are reset to "online" at the start of each day.
    statusHistory.append(dict(nx.get_node_attributes(PG, "status")))

    # Record the total power supplied by the grid after any blackout.
    supplyHistory.append(powerInfo['supply'].agg('sum'))

    # Record the current weather state and temperature.
    weatherHistory.append(currState)
    tempHistory.append(temp)

    # Save a copy of the current power information.
    # This preserves the daily power results for the pollution simulations.
    powerHistory.append(powerInfo.copy())

    # Record the average wind speed for this day.
    windSpeedHistory.append(currAvgSpeed)

    # Generate 24 hourly wind directions for the current day.
    # The wind direction function updates the direction using the weather model.
    directions = []

    for hour in range(24):
        currWindDir = func.nextWindDir(currWindDir)
        directions.append(currWindDir)

    # Save the hourly wind directions for this day.
    windDirHistory.append(directions)

# Run the air pollution simulation.
# It uses the power history, grid, wind speeds, and hourly wind directions
# to calculate the daily CO2 distribution across the EnviroGrid.
#
# NOTE: generatorTestingHistory is recorded above, but is not passed into
# this function call. Therefore, backup-generator test emissions will not
# be included in this air pollution result unless the argument is added.
airHeatMaps = func.runAirPollutionSim(
    PG, powerHistory, state, windSpeedHistory, windDirHistory, generatorTestingHistory=generatorTestingHistory
)

# Run the heat pollution simulation.
# This calculates the daily excess temperature across the EnviroGrid
# using power generation, wind conditions, and the recorded temperatures.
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

# Run the water pollution simulation.
# Passing the already-loaded EnviroGrid ensures the resulting pollution maps
# use the same dimensions and orientation as the grid displayed by the GUI.
waterHeatMaps = wps.runWaterPollutionSim(PG, powerInfo, steps, grid=state)

# Check the final day's water pollution map.
# This reports the number of finite cells, the maximum concentration,
# and the number of cells with a concentration greater than zero.
_w = waterHeatMaps[-1]

print(f"[water] last day: {np.isfinite(_w).sum()} non-land cells, "
      f"max {np.nanmax(_w):.3g} mg/L, cells > 0: {(_w > 0).sum()}")


# Function responsible for launching the graphical user interface.
def runGUI():

    # Pass the EnviroGrid, pollution maps, power grid, and simulation histories
    # to the GUI so the user can view the simulation results.
    gui.run(
        state=state,

        # Daily air pollution maps.
        airHeatMaps=airHeatMaps,

        # Daily heat pollution maps.
        heatHeatMaps=heatHeatMaps,

        # Daily water pollution maps.
        waterHeatMaps=waterHeatMaps,

        # Power-grid information used by the GUI.
        PG=PG,
        attributeTable=attributeTable,
        edgeAttributeTable=edgeAttributeTable,

        # Historical information displayed by the GUI.
        supplyHistory=supplyHistory,
        weatherHistory=weatherHistory,
        temperature=temp,

        # CHANGED: per-day temperature (readout follows the day slider) and the
        # 24 hourly wind directions per day (wind compass).
        tempHistory=tempHistory,
        windDirHistory=windDirHistory,

        # CHANGED: per-day node statuses (offline nodes are drawn hollow on that day).
        statusHistory=statusHistory
    )


# Launch the graphical user interface after all simulations are complete.
runGUI()
