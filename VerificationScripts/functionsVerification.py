import sys
from pathlib import Path
import csv

# Get the path to 'parent_folder' (one level up from this script)
parent_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(parent_dir))

# Import the function from the file in the parent folder
import functions as func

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
