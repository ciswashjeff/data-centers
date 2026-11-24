
import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt
import matplotlib.animation as ani
import networkx as nx
import functions as func
import numexpr as ne
import gui

# --------------------------------------------------
# 1. Load EnviroGrid
# --------------------------------------------------

grid_file = (
    "EnviroGrid samples/Washington County 125/"
    "suburban&urban/0_3_mile_A_minus1_flipped.csv"
)

state = func.loadInitialState(grid_file)

# Get the number of rows and columns in the grid
grid_rows, grid_cols = np.asarray(state).shape[:2]

# --------------------------------------------------
# 2. Initialize simulation records
# --------------------------------------------------

records = {}

for row in range(grid_rows):
    for column in range(grid_cols):
        records[(row, column)] = []

edgeType = {"ehv": [], "hv": [], "p": []}

# --------------------------------------------------
# 3. Load Power Grid
# --------------------------------------------------

PG = func.loadPowerGrid(
    'sample-data/sample_edgelist.csv',
    'sample-data/sample_nodelist.csv'
)

# --------------------------------------------------
# 4. Add Substations
# --------------------------------------------------

# IMPORTANT:
# These values must match the original EnviroGrid generator.
# Do not guess these values.

county = {
    "shape": (grid_rows, grid_cols),
    "left": left,
    "bottom": bottom,
    "cell_m": cell_m,
    "crs": "EPSG:5070"
}

substations = func.add_substations_to_grid(
    county,
    PG,
    csv_file="substations.csv",
    seed=42
)

print(f"Added {len(substations)} substations.")

# --------------------------------------------------
# 5. Load Simulation Attribute Tables
# --------------------------------------------------

attributeTable = pd.read_csv(
    "sample-data/attributeTable.tsv", sep='\t'
).set_index('nodeType')

edgeAttributeTable = pd.read_csv(
    "sample-data/edgeAttributeTable.tsv", sep='\t'
).set_index('edgeType')

ambientMultiplierTable = pd.read_csv(
    "sample-data/ambientMultiplierTable.csv"
).set_index('type')

weatherMultiplierTable = pd.read_csv(
    "sample-data/weatherMultiplierTable.csv"
).set_index('type')

# --------------------------------------------------
# 6. Helper Function for Recording Grid Data
# --------------------------------------------------

def add_to_records(array, index):
    for (row, col), value in np.ndenumerate(array):
        lst = records.setdefault((row, col), [])

        if len(lst) <= index:
            lst.extend([None] * (index + 1 - len(lst)))

        lst[index] = value

    return records

# --------------------------------------------------
# 7. Simulation Settings
# --------------------------------------------------

steps = 10
temp = 25
currState = "Clear"
currAvgSpeed = 5

importance = ['suburban', 'urban', 'datacenter']

supplyHistory = []
weatherHistory = []

# --------------------------------------------------
# 8. Initialize Weather
# --------------------------------------------------

func.initializeWeatherClimate(
    '15301',
    '2024-01-01',
    '2025-01-01'
)

print(func.calculateNodePower(
    PG,
    attributeTable,
    ambientMultiplierTable,
    weatherMultiplierTable,
    temp,
    currAvgSpeed,
    currState
))

# --------------------------------------------------
# 9. Run Simulation
# --------------------------------------------------

for i in range(steps):

    currState = func.nextWeatherState(currState, temp)
    currAvgSpeed = func.nextAvgWindSpeed(currAvgSpeed)

    powerInfo = func.calculateNodePower(
        PG,
        attributeTable,
        ambientMultiplierTable,
        weatherMultiplierTable,
        temp,
        currAvgSpeed,
        currState
    )

    if powerInfo['supply'].agg('sum') < powerInfo['demand'].agg('sum'):

        func.blackout(PG, importance)

        powerInfo = func.calculateNodePower(
            PG,
            attributeTable,
            ambientMultiplierTable,
            weatherMultiplierTable,
            temp,
            currAvgSpeed,
            currState
        )

    supplyHistory.append(powerInfo['supply'].agg('sum'))
    weatherHistory.append(currState)

# --------------------------------------------------
# 10. Run GUI
# --------------------------------------------------

def runGUI():
    gui.run(
        state=state,
        records=records,
        PG=PG,
        attributeTable=attributeTable,
        edgeAttributeTable=edgeAttributeTable,
        supplyHistory=supplyHistory,
        weatherHistory=weatherHistory,
        temperature=temp
    )

runGUI()
