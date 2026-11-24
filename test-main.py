
import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt
import matplotlib.animation as ani
import networkx as nx
import functions as func
import numexpr as ne
import gui

from math import ceil, floor
from enviro_Grid_generator_from_census import MILE_IN_METERS, read_county


"""
INITIALIZATION
"""

# Load EnviroGrid
grid_file = (
    "EnviroGrid samples/Washington County 125/"
    "suburban&urban/0_3_mile_A_minus1_flipped.csv"
)

state = func.loadInitialState(grid_file)
grid_rows, grid_cols = np.asarray(state).shape[:2]

# Initialize EnviroGrid records
records = {}

for row in range(grid_rows):
    for column in range(grid_cols):
        records[(row, column)] = []

# Power edge types
edgeType = {"ehv": [], "hv": [], "p": []}


"""
LOAD POWER GRID
"""

PG = func.loadPowerGrid(
    'sample-data/sample_edgelist.csv',
    'sample-data/sample_nodelist.csv'
)


"""
PREPARE COUNTY GRID INFORMATION FOR SUBSTATIONS
"""

# Washington County, Pennsylvania
county_code = "125"

# EnviroGrid cell width: 0.3 miles
side_miles = 0.3
cell_m = side_miles * MILE_IN_METERS

# Read Washington County census geography
blocks = read_county(county_code)

# Get county boundaries
xmin, ymin, xmax, ymax = blocks.total_bounds

# Calculate grid origin
left = floor(xmin / cell_m) * cell_m
bottom = floor(ymin / cell_m) * cell_m

# Calculate expected grid dimensions
rows = ceil((ymax - bottom) / cell_m)
cols = ceil((xmax - left) / cell_m)

# Information required by add_substations_to_grid()
county = {
    "shape": (rows, cols),
    "left": left,
    "bottom": bottom,
    "cell_m": cell_m,
    "side_miles": side_miles,
    "crs": blocks.crs
}

# Check whether the calculated grid dimensions match EnviroGrid
if (rows, cols) != (grid_rows, grid_cols):
    raise ValueError(
        f"Grid dimensions do not match!\n"
        f"County grid: {(rows, cols)}\n"
        f"EnviroGrid: {(grid_rows, grid_cols)}\n"
        "Check the grid origin, resolution, and county boundaries "
        "before adding substations."
    )


"""
ADD SUBSTATIONS TO POWER GRID
"""

substations = func.add_substations_to_grid(
    county,
    PG,
    csv_file="substations.csv",
    seed=42
)

print(f"\nAdded {len(substations)} substations to the power grid.")

# Display added substations
for node_id in substations:
    print(node_id, PG.nodes[node_id])


"""
LOAD ATTRIBUTE TABLES
"""

attributeTable = pd.read_csv(
    "sample-data/attributeTable.tsv",
    sep='\t'
).set_index('nodeType')

edgeAttributeTable = pd.read_csv(
    "sample-data/edgeAttributeTable.tsv",
    sep='\t'
).set_index('edgeType')

ambientMultiplierTable = pd.read_csv(
    "sample-data/ambientMultiplierTable.csv"
).set_index('type')

weatherMultiplierTable = pd.read_csv(
    "sample-data/weatherMultiplierTable.csv"
).set_index('type')


"""
TEST OUTPUTS
"""

print("\nPower Grid:")
print(PG)

print("\nPower Grid Edges:")
print(list(PG.edges(data=True)))

print("\nPower Grid Nodes:")
print(list(PG.nodes(data=True)))

print("\nAttribute Table:")
print(attributeTable)

print("\nEdge Attribute Table:")
print(edgeAttributeTable)

print("\nAmbient Multiplier Table:")
print(ambientMultiplierTable)

print("\nWeather Multiplier Table:")
print(weatherMultiplierTable)


"""
DATA RECORDING FUNCTION
"""

def add_to_records(array, index):
    """
    Store each value of a 2D array in records under its
    corresponding (row, column) coordinate.
    """

    for (row, col), value in np.ndenumerate(array):
        lst = records.setdefault((row, col), [])

        # Pad the list with None if needed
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

supplyHistory = []
weatherHistory = []

func.initializeWeatherClimate(
    '15301',
    '2024-01-01',
    '2025-01-01'
)

print(
    func.calculateNodePower(
        PG,
        attributeTable,
        ambientMultiplierTable,
        weatherMultiplierTable,
        temp,
        currAvgSpeed,
        currState
    )
)

for i in range(steps):

    # Update weather and wind
    currState = func.nextWeatherState(currState, temp)
    currAvgSpeed = func.nextAvgWindSpeed(currAvgSpeed)

    # Calculate power supply and demand
    powerInfo = func.calculateNodePower(
        PG,
        attributeTable,
        ambientMultiplierTable,
        weatherMultiplierTable,
        temp,
        currAvgSpeed,
        currState
    )

    # Check whether a blackout is needed
    if powerInfo['supply'].agg('sum') < powerInfo['demand'].agg('sum'):

        func.blackout(PG, importance)

        # Recalculate power after blackout
        powerInfo = func.calculateNodePower(
            PG,
            attributeTable,
            ambientMultiplierTable,
            weatherMultiplierTable,
            temp,
            currAvgSpeed,
            currState
        )

    # Save simulation results
    supplyHistory.append(powerInfo['supply'].agg('sum'))
    weatherHistory.append(currState)


"""
RUN GUI
"""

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
