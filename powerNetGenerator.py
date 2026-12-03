import networkx as nx
import pandas as pd
import numpy as np

import powerPlantLocations as ppl
import functions as func
import enviro_Grid_generator_from_census as evg
import dataCenterLocations as dcl

PG = nx.DiGraph()



powerPlantLoc  = ppl.getCountyPowerPlants(operating_only=True)
powerPlantTypes = ["solar","wind","hydroelectric","nuclear","thermal","coal","gas"]

for x in powerPlantLoc:
    PG.add_node((x['col'],x['row']),status="online",
    type=next((n for n in powerPlantTypes if n in x['type'].lower()), None))

powerPlantLoc = ppl.getCountyPowerPlants(operating_only=False)
'''
for x in powerPlantLoc:
    PG.add_node((x['col'],x['row']),status="online",
    type=next((n for n in powerPlantTypes if n in x['type'].lower()), None))

'''

# Read Washington County using read_county from evg.py.
blocks = evg.read_county("125")

# Create the county information required by add_substations_to_grid.
side_miles = 0.3
cell_m = side_miles * evg.MILE_IN_METERS

from math import floor

xmin, ymin, xmax, ymax = blocks.total_bounds
left = floor(xmin / cell_m) * cell_m
bottom = floor(ymin / cell_m) * cell_m

# Obtain the grid dimensions using the existing make_grid function.
cells, rows, cols = evg.make_grid(blocks, side_miles)

county = {
    "left": left,
    "bottom": bottom,
    "cell_m": cell_m,
    "shape": (rows, cols),
    "crs": blocks.crs
}

# Add substations using the improved function from functions.py.
substationLoc = func.addSubstationsToGrid(
    county, PG, csv_file="substations.csv", seed=42
)

print(list(PG.nodes(data=True)))


nodes = [n for n in PG.nodes]


def addEdges(PG):
    edges = []
    for n in PG.nodes:
        neighborTypes = []
        if PG.nodes[n]['type'] in ['solar', 'hydroelectric', 'wind', 'thermal', 'nuclear']:
            neighborTypes = ['tsub']
        elif PG.nodes[n]['type'] == 'tsub':
            neighborTypes = ['tsub', 'dsub']
        elif PG.nodes[n]['type'] == 'dsub':
            neighborTypes = ['dsub', 'urban', 'suburban']
        if neighborTypes:
            potentialNeighbors = [n for n in PG.nodes if PG.nodes[n]['type'] in neighborTypes]
            if potentialNeighbors:
                if n in potentialNeighbors:
                    potentialNeighbors.remove(n)
                distances = {x: ((eval(x)[0]-eval(n)[0])**2 + (eval(x)[1]-eval(n)[1])**2)**0.5 for x in potentialNeighbors}
                closestNeighbor = min(distances, key=distances.get)
                edges.append((n, closestNeighbor))
    PG.add_edges_from(edges)


#print(powerPlantLoc)
'''
print("\n--- NODE ATTRIBUTE TYPES ---")

for node, attributes in PG.nodes(data=True):
    print(f"\nNode: {node}")
    for attribute, value in attributes.items():
        print(f"  {attribute}: {type(value).__name__} = {value}")
'''

#print(powerPlantLoc)
