import networkx as nx
import pandas as pd
import numpy as np

import powerPlantLocations as ppl
import addSubstations as ssl
import dataCenterLocations as dcl


powerPlantLoc  = ppl.getCountyPowerPlants()
substationLoc = ssl.addSubstationsToGrid(125, PG, csv_file="substations.csv", seed=None):
dataCenterLoc = dcl.addDataCenters(PG)

print(powerPlantLoc)