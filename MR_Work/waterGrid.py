import geopandas as gpd

# 1. Load Pennsylvania counties
counties = gpd.read_file(
    "GIS_Data/PaCounty2026_07.shp"
)

# 2. Select Washington County
washington_county = counties[
    counties["COUNTY_NAM"] == "WASHINGTON"
]

# 3. Load Pennsylvania waterways
gdb_path = "GIS_Data/waterways/waterways.gdb"

flowlines = gpd.read_file(
    gdb_path,
    layer="hydro_3dhp_all_flowline_PA"
)

# 4. Match coordinate systems
washington_county = washington_county.to_crs(
    flowlines.crs
)

# 5. Clip waterways to Washington County
washington_flowlines = gpd.clip(
    flowlines,
    washington_county
)

# 6. Display results
print("Washington County waterways loaded successfully!")
print("Total waterways:", len(washington_flowlines))
print(washington_flowlines["featuretypelabel"].value_counts())


# --------------------------------
# 6. CREATE THE WATERWAY GRID
# --------------------------------

import numpy as np
import pandas as pd
from shapely.geometry import box

# Grid dimensions
ROWS = 125
COLS = 133

# Get Washington County's geographic boundaries
min_x, min_y, max_x, max_y = washington_county.total_bounds

# Calculate cell dimensions
cell_width = (max_x - min_x) / COLS
cell_height = (max_y - min_y) / ROWS

print("\nGrid Information")
print("Rows:", ROWS)
print("Columns:", COLS)
print("Cell width:", cell_width)
print("Cell height:", cell_height)

# Start with every cell outside the county
water_grid = np.full((ROWS, COLS), -1, dtype=int)

# --------------------------------
# 7. CREATE GRID CELL POLYGONS
# --------------------------------

grid_cells = []

for row in range(ROWS):

    for col in range(COLS):

        # Calculate cell boundaries
        left = min_x + col * cell_width
        right = left + cell_width

        top = max_y - row * cell_height
        bottom = top - cell_height

        # Create cell polygon
        cell_polygon = box(
            left,
            bottom,
            right,
            top
        )

        cell_id = row * COLS + col

        grid_cells.append({
            "cell_id": cell_id,
            "row": row,
            "col": col,
            "geometry": cell_polygon
        })

# Convert cells into a GeoDataFrame
grid_gdf = gpd.GeoDataFrame(
    grid_cells,
    geometry="geometry",
    crs=washington_county.crs
)

# --------------------------------
# 8. IDENTIFY COUNTY CELLS
# --------------------------------

county_cells = gpd.sjoin(
    grid_gdf,
    washington_county[["geometry"]],
    how="inner",
    predicate="intersects"
)

# Mark cells inside or touching the county as land
for _, cell in county_cells.iterrows():

    row = cell["row"]
    col = cell["col"]

    water_grid[row, col] = 0

# --------------------------------
# 9. IDENTIFY WATERWAY CELLS
# --------------------------------

# Only check cells that intersect Washington County
inside_grid = grid_gdf[
    grid_gdf["cell_id"].isin(county_cells["cell_id"])
]

water_cells = gpd.sjoin(
    inside_grid,
    washington_flowlines[["geometry"]],
    how="inner",
    predicate="intersects"
)

# Mark waterway cells
for _, cell in water_cells.iterrows():

    row = cell["row"]
    col = cell["col"]

    water_grid[row, col] = 1

# --------------------------------
# 10. SAVE WATERWAY GRID
# --------------------------------

# Convert column numbers into Excel-style labels
def excel_column_name(number):

    name = ""

    while number > 0:
        number, remainder = divmod(number - 1, 26)
        name = chr(65 + remainder) + name

    return name

column_names = [
    excel_column_name(col + 1)
    for col in range(COLS)
]

grid_df = pd.DataFrame(
    water_grid,
    columns=column_names
)

# Save CSV
grid_df.to_csv(
    "waterway_grid.csv",
    index=False
)

# --------------------------------
# 11. DISPLAY RESULTS
# --------------------------------

print("\nWaterway Grid Created Successfully!")

print("Grid dimensions:", water_grid.shape)

print("\nCell Counts:")

unique_values, counts = np.unique(
    water_grid,
    return_counts=True
)

for value, count in zip(unique_values, counts):

    print(f"Value {value}: {count} cells")

print("\nSaved as waterway_grid.csv")
