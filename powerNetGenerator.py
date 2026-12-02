import networkx as nx
import pandas as pd
import numpy as np

import powerPlantLocations as ppl
import addSubstations as ssl
import functions as func


PG = nx.Graph()


    
powerPlantLoc  = ppl.getCountyPowerPlants(operating_only=True)
powerPlantTypes = ["solar","wind","hydroelectric","nuclear","thermal","coal","gas"]

for x in powerPlantLoc:
    PG.add_node((x['col'],x['row']),status="online",
    type=next((n for n in powerPlantTypes if n in x['type'].lower()), None))

powerPlantLoc = ppl.getCountyPowerPlants(operating_only=False)    

for x in powerPlantLoc:
    PG.add_node((x['col'],x['row']),status="online",
    type=next((n for n in powerPlantTypes if n in x['type'].lower()), None))
    
substationLoc = ssl.addSubstationsToGrid(county, PG, csv_file="substations.csv", seed=None)
dataCenterLoc = dcl.addDataCenters(PG)
func.addSubstationsToGrid(PG)
print(list(PG.nodes(data=True)))

'''
nodes = [n for n in PG.nodes]
for col in powerNodes:
    listofType = list(powerNodes[col])
    combinedList = dict(zip(nodes, listofType))
    nx.set_node_attributes(PG, combinedList, col)
        
        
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
'''

#print(powerPlantLoc)