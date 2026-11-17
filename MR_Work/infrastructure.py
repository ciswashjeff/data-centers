
import pandas as pd
import numpy as np

# --------------------------------
# LOAD THE WASHINGTON COUNTY GRID
# --------------------------------

water_grid = pd.read_csv("waterway_grid.csv").to_numpy(dtype=int)

ROWS, COLS = water_grid.shape

print("Washington County grid loaded!")
print("Rows:", ROWS)
print("Columns:", COLS)

# --------------------------------
# FIND AVAILABLE LAND LOCATIONS
# --------------------------------

#print("\nAVAILABLE LAND LOCATIONS:")

#land_locations = np.argwhere(water_grid == 0)

#print("Total available land cells:", len(land_locations))

#print("\nFirst 20 available locations:")

#for row, col in land_locations[:20]:
    #print(f"Row {row + 1}, Column {col + 1}")

# --------------------------------
# ENTER INFRASTRUCTURE LOCATIONS
# --------------------------------

# Enter locations using row and column numbers.
# Row 1, Column 1 is the top-left corner.
#
# Valid facility types:
# "Data Center"
# "Power Plant"
# "Substation"

infrastructure = [

    {
        "name": "Data Center 1",
        "type": "Data Center",
        "row": 1,
        "col": 21
    },

    {
        "name": "Power Plant 1",
        "type": "Power Plant",
        "row": 2,
        "col": 20
    },

    {
        "name": "Substation 1",
        "type": "Substation",
        "row": 3,
        "col": 29
    }

]


# --------------------------------
# VALIDATE INFRASTRUCTURE PLACEMENT
# --------------------------------

occupied_locations = set()
valid_locations = []

for facility in infrastructure:

    # Check for missing information
    if not all(key in facility for key in ["name", "type", "row", "col"]):
        print("Incomplete entry:", facility)
        continue

    name = facility["name"]
    facility_type = facility["type"]

    # Convert coordinates to Python indexes
    row = int(facility["row"]) - 1
    col = int(facility["col"]) - 1

    print(f"\nChecking {name}: Row {row + 1}, Column {col + 1}")

    # Check grid boundaries
    if not (0 <= row < ROWS and 0 <= col < COLS):
        print("Location is outside the grid.")
        continue

    # Display the grid value
    cell_value = water_grid[row, col]
    print("Grid value:", cell_value)

    # Check facility type
    if facility_type not in ["Data Center", "Power Plant", "Substation"]:
        print("Invalid facility type:", facility_type)
        continue

    # Check whether location is land
    if cell_value == -1:
        print("Location is outside Washington County.")
        continue

    elif cell_value == 1:
        print("Location is on a waterway.")
        continue

    # Check for overlapping facilities
    if (row, col) in occupied_locations:
        print("Location is already occupied.")
        continue

    # Save valid location
    occupied_locations.add((row, col))

    valid_locations.append({
        "name": name,
        "type": facility_type,
        "row": row + 1,
        "col": col + 1
    })

    print(f"{name} successfully placed!")


# --------------------------------
# SAVE INFRASTRUCTURE LOCATIONS
# --------------------------------

if valid_locations:

    infrastructure_df = pd.DataFrame(valid_locations)

    infrastructure_df.to_csv(
        "infrastructure_locations.csv",
        index=False
    )

    print("\nInfrastructure placement complete!")
    print(infrastructure_df)

    print("\nFacility totals:")
    print(infrastructure_df["type"].value_counts())

    print("\nSaved as infrastructure_locations.csv")

else:
    print("\nNo valid facilities have been placed yet.")
    print("Enter locations in the infrastructure list in Section 2.")

