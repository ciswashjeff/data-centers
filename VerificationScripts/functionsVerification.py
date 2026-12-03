import sys
from pathlib import Path
import csv
import numpy as np
import pandas as pd

# Get the path to 'parent_folder' (one level up from this script)
parent_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(parent_dir))

# Import the function from the file in the parent folder
import functions as func

def verify1():
    initState = func.loadInitialState("sample-data/sample-EnviroGrid.csv")
    with open("sample-data/sample-EnviroGrid.csv", mode="r", newline="", encoding="utf-8") as file:
        currI = 0
        for row in file:
            intRow = [int(x) for x in row.strip().split(",")]
            print(intRow)
            print(initState[currI])
            if intRow == initState[currI]:
                print("row matches!")
            else:
                print("File incorrectly read")
                break

            currI += 1

def verify2():
    PG = func.loadPowerGrid('sample-data/sample_edgelist.csv', 'sample-data/sample_nodelist.csv')

    attributeTable = pd.read_csv("sample-data/attributeTable.tsv", sep='\t').set_index('nodeType')
    # attributeTable.loc[:,:] = 1

    weatherMultiplierTable = pd.read_csv("sample-data/weatherMultiplierTable.csv").set_index('type')
    # weatherMultiplierTable.loc[:,:] = 1

    ambientMultiplierTable = pd.read_csv("sample-data/ambientMultiplierTable.csv").set_index('type')
    # ambientMultiplierTable.loc[:,:] = "2"

    for weatherType in ["Clear","Raining","Storm","Snowing"]:
        testWMT = weatherMultiplierTable.copy()
        testWMT.loc[:,weatherType] = 0
        print("Weather type removed: " + weatherType)
        print(func.calculateNodePower(PG, attributeTable, ambientMultiplierTable, testWMT, 30, 30, weatherType))
        print()

    for temp in range(0, 100, 10):
        print("Isolated at a temp of " + str(temp))
        print(func.calculateNodePower(PG, attributeTable, ambientMultiplierTable, weatherMultiplierTable, temp, 30, weatherType))
        print()

verify2()
