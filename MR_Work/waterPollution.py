
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import heapq


# --------------------------------
# 1. LOAD THE GRID AND INFRASTRUCTURE
# --------------------------------

def load_water_grid():

    data = pd.read_csv("waterway_grid.csv")

    return data.to_numpy(dtype=int)


def load_infrastructure():

    data = pd.read_csv("infrastructure_locations.csv")

    return data


# --------------------------------
# 2. SET SIMULATION PARAMETERS
# --------------------------------

# Approximate dimensions of one grid cell, in miles.
# These are provisional estimates and can be refined later.

CELL_WIDTH_MILES = 0.354
CELL_HEIGHT_MILES = 0.382

# Pollution reduction:
# Pollution decreases by 5% for every mile traveled.

POLLUTION_REDUCTION = 0.05

# Initial pollution amounts for each facility type.
# These are example pollution index values, NOT measured emissions.
# We can adjust these later based on research.

POLLUTION_LEVELS = {
    "Data Center": 100,
    "Power Plant": 150,
    "Substation": 20
}


# --------------------------------
# 3. FIND THE NEAREST WATERWAY CELL
# --------------------------------

def find_nearest_water(row, col, water_grid):

    water_cells = np.argwhere(water_grid == 1)

    if len(water_cells) == 0:
        raise ValueError("No waterways were found in the grid.")

    # Calculate the distance from the facility
    # to every waterway cell.

    row_distances = (
        water_cells[:, 0] - row
    ) * CELL_HEIGHT_MILES

    col_distances = (
        water_cells[:, 1] - col
    ) * CELL_WIDTH_MILES

    distances = np.sqrt(
        row_distances ** 2 + col_distances ** 2
    )

    nearest_index = np.argmin(distances)

    nearest_row, nearest_col = water_cells[nearest_index]

    nearest_distance = distances[nearest_index]

    return nearest_row, nearest_col, nearest_distance


# --------------------------------
# 4. SPREAD POLLUTION THROUGH WATERWAYS
# --------------------------------

def spread_pollution(
    pollution_grid,
    water_grid,
    source_row,
    source_col,
    initial_pollution,
    distance_to_water
):

    rows, cols = water_grid.shape

    # Track distance traveled through waterways.

    distance_grid = np.full(
        (rows, cols),
        np.inf
    )

    # Start at the nearest waterway cell.

    distance_grid[source_row, source_col] = 0

    queue = [(0, source_row, source_col)]

    # Check all eight surrounding cells.

    directions = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (-1, 1),
        (1, -1),
        (1, 1)
    ]

    while queue:

        current_distance, row, col = heapq.heappop(queue)

        if current_distance > distance_grid[row, col]:
            continue

        for dr, dc in directions:

            new_row = row + dr
            new_col = col + dc

            # Check grid boundaries.

            if not (
                0 <= new_row < rows
                and 0 <= new_col < cols
            ):
                continue

            # Pollution can only travel through waterway cells.

            if water_grid[new_row, new_col] != 1:
                continue

            # Calculate distance between cells.

            step_distance = np.sqrt(
                (dr * CELL_HEIGHT_MILES) ** 2
                +
                (dc * CELL_WIDTH_MILES) ** 2
            )

            new_distance = current_distance + step_distance

            # Update if this is a shorter route.

            if new_distance < distance_grid[new_row, new_col]:

                distance_grid[new_row, new_col] = new_distance

                heapq.heappush(
                    queue,
                    (new_distance, new_row, new_col)
                )

    # Add this facility's pollution to reachable waterways.

    for row in range(rows):

        for col in range(cols):

            if water_grid[row, col] == 1:

                water_distance = distance_grid[row, col]

                if np.isfinite(water_distance):

                    total_distance = (
                        distance_to_water + water_distance
                    )

                    pollution_remaining = (
                        initial_pollution
                        *
                        (1 - POLLUTION_REDUCTION) ** total_distance
                    )

                    pollution_grid[row, col] += pollution_remaining


# --------------------------------
# 5. CALCULATE POLLUTION FROM FACILITIES
# --------------------------------

def calculate_water_pollution(water_grid, infrastructure):

    rows, cols = water_grid.shape

    pollution_grid = np.zeros((rows, cols))

    for _, facility in infrastructure.iterrows():

        facility_name = facility["name"]

        facility_type = facility["type"]

        # Convert saved coordinates to Python indexes.

        facility_row = int(facility["row"]) - 1
        facility_col = int(facility["col"]) - 1

        # Get the pollution amount for this facility.

        initial_pollution = POLLUTION_LEVELS[facility_type]

        # Find the nearest waterway.

        water_row, water_col, distance_to_water = (
            find_nearest_water(
                facility_row,
                facility_col,
                water_grid
            )
        )

        print("\nProcessing:", facility_name)

        print("Facility type:", facility_type)

        print(
            "Nearest waterway distance:",
            round(distance_to_water, 3),
            "miles"
        )

        # Spread pollution through connected waterways.

        spread_pollution(
            pollution_grid,
            water_grid,
            water_row,
            water_col,
            initial_pollution,
            distance_to_water
        )

    return pollution_grid


# --------------------------------
# 6. CREATE THE WATER POLLUTION HEATMAP
# --------------------------------

def create_water_heatmap(
    water_grid,
    pollution_grid,
    infrastructure
):

    # Only display pollution on waterway cells.

    display_grid = np.where(
        water_grid == 1,
        pollution_grid,
        np.nan
    )

    plt.figure(figsize=(12, 9))

    plt.imshow(
        display_grid,
        cmap="Blues",
        origin="upper"
    )

    plt.colorbar(label="Water Pollution Index")

    # Display facility locations.

    for _, facility in infrastructure.iterrows():

        row = int(facility["row"]) - 1
        col = int(facility["col"]) - 1

        plt.scatter(
            col,
            row,
            marker="x",
            s=80,
            label=facility["name"]
        )

    plt.title("Washington County Water Pollution Heatmap")

    plt.xlabel("Grid Columns")

    plt.ylabel("Grid Rows")

    plt.legend()

    plt.tight_layout()

    plt.savefig("water_pollution_heatmap.png")

    plt.show()


# --------------------------------
# 7. RUN THE SIMULATION
# --------------------------------

water_grid = load_water_grid()

infrastructure = load_infrastructure()

pollution_grid = calculate_water_pollution(
    water_grid,
    infrastructure
)

# Save the pollution grid.

pollution_df = pd.DataFrame(pollution_grid)

pollution_df.to_csv(
    "water_pollution_grid.csv",
    index=False
)

# Create the heatmap.

create_water_heatmap(
    water_grid,
    pollution_grid,
    infrastructure
)

print("\nWater Pollution Simulation Complete!")

print("Saved water_pollution_grid.csv")

print("Saved water_pollution_heatmap.png")
