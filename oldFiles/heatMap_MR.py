import numpy as np
import matplotlib.pyplot as plt

# --------------------------------
# 1. CALCULATE AIR POLLUTION
# --------------------------------

def calculate_air_pollution(co2, emissions, wind_factor, wind_direction):

    air_pollution = co2 + emissions

    # Simulate wind movement
    shifted_pollution = np.zeros_like(air_pollution)

    if wind_direction == "E":
        shifted_pollution[:, 1:] = air_pollution[:, :-1] * wind_factor
    elif wind_direction == "W":
        shifted_pollution[:, :-1] = air_pollution[:, 1:] * wind_factor
    elif wind_direction == "N":
        shifted_pollution[:-1, :] = air_pollution[1:, :] * wind_factor
    elif wind_direction == "S":
        shifted_pollution[1:, :] = air_pollution[:-1, :] * wind_factor

    return air_pollution + shifted_pollution


# --------------------------------
# 2. CALCULATE WATER POLLUTION
# --------------------------------

def calculate_water_pollution(water_sources, water_mask, downstream_direction="E"):

    water_pollution = np.zeros_like(water_sources)

    rows, cols = water_sources.shape

    for r in range(rows):
        for c in range(cols):

            if water_mask[r, c]:
                water_pollution[r, c] += water_sources[r, c]

                if downstream_direction == "E" and c + 1 < cols:
                    if water_mask[r, c + 1]:
                        water_pollution[r, c + 1] += water_sources[r, c] * 0.5

                elif downstream_direction == "W" and c - 1 >= 0:
                    if water_mask[r, c - 1]:
                        water_pollution[r, c - 1] += water_sources[r, c] * 0.5

                elif downstream_direction == "N" and r - 1 >= 0:
                    if water_mask[r - 1, c]:
                        water_pollution[r - 1, c] += water_sources[r, c] * 0.5

                elif downstream_direction == "S" and r + 1 < rows:
                    if water_mask[r + 1, c]:
                        water_pollution[r + 1, c] += water_sources[r, c] * 0.5

    return water_pollution


# --------------------------------
# 3. CREATE POLLUTION HEATMAP
# --------------------------------

def create_pollution_heatmap(cell_type, air_pollution, water_pollution):

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    air_display = np.where(cell_type == "A", air_pollution, np.nan)
    water_display = np.where(cell_type == "W", water_pollution, np.nan)

    air_plot = axes[0].imshow(air_display, cmap="Reds")
    axes[0].set_title("Air Pollution")
    axes[0].set_xlabel("County Grid Column")
    axes[0].set_ylabel("County Grid Row")
    fig.colorbar(air_plot, ax=axes[0], label="Air Pollution Level")

    water_plot = axes[1].imshow(water_display, cmap="Blues")
    axes[1].set_title("Water Pollution")
    axes[1].set_xlabel("County Grid Column")
    axes[1].set_ylabel("County Grid Row")
    fig.colorbar(water_plot, ax=axes[1], label="Water Pollution Level")

    plt.tight_layout()
    plt.show()

# --------------------------------
#  SAMPLE SIMULATION DATA
# --------------------------------

# 5 x 5 county grid
rows, cols = 5, 5

# A = Air, W = Water
cell_type = np.array([
    ["A", "A", "W", "A", "A"],
    ["A", "W", "W", "A", "A"],
    ["A", "A", "W", "W", "A"],
    ["A", "A", "A", "W", "A"],
    ["W", "A", "A", "A", "A"]
])

# Identify water cells
water_mask = cell_type == "W"

# --------------------------------
# AIR POLLUTION TEST DATA
# --------------------------------

co2 = np.array([
    [10, 20, 0, 15, 10],
    [15, 0,  0, 20, 10],
    [10, 15, 0,  0, 20],
    [10, 10, 15, 0, 10],
    [0,  20, 10, 15, 10]
])

emissions = np.array([
    [2, 3, 0, 2, 1],
    [2, 0,  0, 3, 2],
    [1, 2,  0,  0, 3],
    [1, 2,  2,  0, 1],
    [0,  3, 1,  2, 2]
])

# Wind settings
wind_factor = 0.50
wind_direction = "E"

air_pollution = calculate_air_pollution(
    co2,
    emissions,
    wind_factor,
    wind_direction
)

# --------------------------------
# WATER POLLUTION TEST DATA
# --------------------------------

water_sources = np.zeros((rows, cols))

water_sources[1, 1] = 100

# Water flows east
water_pollution = calculate_water_pollution(
    water_sources,
    water_mask,
    downstream_direction="E"
)

# --------------------------------
# CLEAN UP POLLUTION DATA
# --------------------------------

# Remove air pollution from water cells
air_pollution[water_mask] = 0

# Remove water pollution from air cells
water_pollution[~water_mask] = 0

# --------------------------------
# DISPLAY RESULTS
# --------------------------------

print("Air Pollution Results:")
print(air_pollution)

print("\nWater Pollution Results:")
print(water_pollution)

# Display heatmap
create_pollution_heatmap(
    cell_type,
    air_pollution,
    water_pollution
)
