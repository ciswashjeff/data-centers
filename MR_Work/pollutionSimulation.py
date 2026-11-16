# This simulation uses three simplified assumptions:
# 1. Facility pollution values are example indices, not measured emissions.
# 2. Wind speed determines how much pollution moves across the grid.
# 3. Water pollution spreads to one adjacent water cell rather than
#    following actual stream flow.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Import the weather generator.
# Change weatherGenerator if your weather Python file has another name.
from weatherGenerator import generateDailyWeather


# ==========================================
# 1. AIR POLLUTION CALCULATION
# ==========================================

def calculate_air_pollution(
    previous_pollution,
    emissions,
    wind_factor,
    wind_direction
):

    # Retain 90% of the previous day's pollution.
    remaining_pollution = previous_pollution * 0.90

    # Add new emissions from facilities.
    current_pollution = remaining_pollution + emissions

    # Calculate the percentage of pollution moved by wind.
    # Maximum movement is 25% per day.
    movement_fraction = 0.25 * wind_factor

    # Create an empty grid for pollution movement.
    shifted_pollution = np.zeros_like(current_pollution)

    # Keep the portion that does not move.
    stationary_pollution = (
        current_pollution * (1 - movement_fraction)
    )

    # Move pollution one grid cell in the wind direction.
    if wind_direction == "E":
        shifted_pollution[:, 1:] = (
            current_pollution[:, :-1] * movement_fraction
        )

    elif wind_direction == "W":
        shifted_pollution[:, :-1] = (
            current_pollution[:, 1:] * movement_fraction
        )

    elif wind_direction == "N":
        shifted_pollution[:-1, :] = (
            current_pollution[1:, :] * movement_fraction
        )

    elif wind_direction == "S":
        shifted_pollution[1:, :] = (
            current_pollution[:-1, :] * movement_fraction
        )

    # Combine stationary and moved pollution.
    return stationary_pollution + shifted_pollution


# ==========================================
# 2. RAINFALL REDUCTION
# ==========================================

def apply_rainfall_reduction(air_pollution, precipitation):

    # Assume rainfall removes 75% of air pollution.
    if pd.notna(precipitation) and precipitation > 0:

        air_pollution = air_pollution * 0.75

    return air_pollution


# ==========================================
# 3. WATER POLLUTION CALCULATION
# ==========================================

def calculate_water_pollution(
    water_sources,
    water_mask,
    downstream_direction="E"
):

    water_pollution = np.zeros_like(water_sources)

    rows, cols = water_sources.shape

    for r in range(rows):
        for c in range(cols):

            if water_mask[r, c]:

                # Add pollution at its source.
                water_pollution[r, c] += water_sources[r, c]

                # Spread pollution east.
                if downstream_direction == "E" and c + 1 < cols:

                    if water_mask[r, c + 1]:
                        water_pollution[r, c + 1] += (
                            water_sources[r, c] * 0.5
                        )

                # Spread pollution west.
                elif downstream_direction == "W" and c - 1 >= 0:

                    if water_mask[r, c - 1]:
                        water_pollution[r, c - 1] += (
                            water_sources[r, c] * 0.5
                        )

                # Spread pollution north.
                elif downstream_direction == "N" and r - 1 >= 0:

                    if water_mask[r - 1, c]:
                        water_pollution[r - 1, c] += (
                            water_sources[r, c] * 0.5
                        )

                # Spread pollution south.
                elif downstream_direction == "S" and r + 1 < rows:

                    if water_mask[r + 1, c]:
                        water_pollution[r + 1, c] += (
                            water_sources[r, c] * 0.5
                        )

    return water_pollution


# ==========================================
# 4. CREATE INFRASTRUCTURE EMISSIONS GRID
# ==========================================

def create_emissions_grid(grid_shape):

    emissions = np.zeros(grid_shape)

    facilities = pd.read_csv(
        "infrastructure_locations.csv"
    )

    # Example air pollution index values.
    pollution_levels = {
        "Data Center": 100,
        "Power Plant": 150,
        "Substation": 20
    }

    for _, facility in facilities.iterrows():

        row = int(facility["row"])
        col = int(facility["col"])

        facility_type = facility["type"]

        # Check that the facility is inside the grid.
        if not (
            0 <= row < grid_shape[0]
            and 0 <= col < grid_shape[1]
        ):
            raise ValueError(
                f"Invalid facility location: row {row}, col {col}"
            )

        if facility_type not in pollution_levels:
            raise ValueError(
                f"Unknown facility type: {facility_type}"
            )

        emissions[row, col] += pollution_levels[facility_type]

    return emissions


# ==========================================
# 5. CREATE WATER POLLUTION SOURCES
# ==========================================

def create_water_source_grid(grid_shape, water_mask):

    water_sources = np.zeros(grid_shape)

    facilities = pd.read_csv(
        "infrastructure_locations.csv"
    )

    # Example water pollution index values.
    water_pollution_levels = {
        "Data Center": 50,
        "Power Plant": 100,
        "Substation": 10
    }

    # Identify all waterway cells.
    water_locations = np.argwhere(water_mask)

    if len(water_locations) == 0:
        return water_sources

    for _, facility in facilities.iterrows():

        row = int(facility["row"])
        col = int(facility["col"])

        facility_type = facility["type"]

        if facility_type not in water_pollution_levels:
            continue

        # Find the nearest waterway cell.
        distances = np.sum(
            (water_locations - np.array([row, col])) ** 2,
            axis=1
        )

        nearest_water = water_locations[np.argmin(distances)]

        water_row, water_col = nearest_water

        water_sources[water_row, water_col] += (
            water_pollution_levels[facility_type]
        )

    return water_sources


# ==========================================
# 6. GENERATE RANDOM WIND DIRECTION
# ==========================================

def generate_wind_direction():

    # Each direction has an equal 25% probability.
    directions = ["N", "S", "E", "W"]

    return np.random.choice(directions)


# ==========================================
# 7. CREATE POLLUTION HEATMAP
# ==========================================

def create_pollution_heatmap(
    air_pollution,
    water_pollution,
    water_mask,
    day,
    air_vmax,
    water_vmax,
    filename
):

    # Hide water cells on the air pollution map.
    air_display = air_pollution.copy()
    air_display[water_mask] = np.nan

    # Hide land cells on the water pollution map.
    water_display = water_pollution.copy()
    water_display[~water_mask] = np.nan

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Air pollution heatmap.
    air_plot = axes[0].imshow(
        air_display,
        cmap="Reds",
        vmin=0,
        vmax=air_vmax
    )

    axes[0].set_title(
        f"Air Pollution - Day {day}"
    )

    axes[0].set_xlabel("County Grid Column")
    axes[0].set_ylabel("County Grid Row")

    fig.colorbar(
        air_plot,
        ax=axes[0],
        label="Air Pollution Index"
    )

    # Water pollution heatmap.
    water_plot = axes[1].imshow(
        water_display,
        cmap="Blues",
        vmin=0,
        vmax=water_vmax
    )

    axes[1].set_title(
        f"Water Pollution - Day {day}"
    )

    axes[1].set_xlabel("County Grid Column")
    axes[1].set_ylabel("County Grid Row")

    fig.colorbar(
        water_plot,
        ax=axes[1],
        label="Water Pollution Index"
    )

    plt.tight_layout()

    # Save the heatmap.
    plt.savefig(filename, dpi=300)

    # Close the figure to avoid keeping multiple figures open.
    plt.close(fig)


# ==========================================
# 8. RUN THE POLLUTION SIMULATION
# ==========================================

def run_pollution_simulation(days=30):

    # Load Washington County waterway grid.
    water_grid = pd.read_csv(
        "waterway_grid.csv",
        header=None
    ).to_numpy()

    # Identify land and water cells.
    water_mask = water_grid == 1
    land_mask = water_grid == 0

    # Create infrastructure emissions.
    emissions = create_emissions_grid(
        water_grid.shape
    )

    # Keep emissions on land.
    emissions[~land_mask] = 0

    # Background CO2 grid.
    # Currently zero because measured background CO2
    # has not yet been connected to the simulation.
    co2_grid = np.zeros(water_grid.shape)

    # Store air pollution carried over from previous days.
    air_pollution_state = co2_grid.copy()

    # Create water pollution sources.
    water_sources = create_water_source_grid(
        water_grid.shape,
        water_mask
    )

    # Calculate water pollution.
    # Eastward spreading is a temporary assumption.
    water_pollution = calculate_water_pollution(
        water_sources,
        water_mask,
        downstream_direction="E"
    )

    # Generate weather using the Markov chain.
    weather_history = generateDailyWeather(days)

    if len(weather_history) == 0:
        raise ValueError("The weather generator returned no weather data.")

    # Store daily simulation results.
    daily_results = []

    # Store selected days for heatmap comparison.
    heatmap_snapshots = {}

    # Store the latest air pollution grid.
    final_air_pollution = None

    # Process each generated weather day.
    for weather in weather_history:

        day = weather["day"]

        wind_speed = weather["wind_speed"]
        precipitation = weather["precipitation"]

        # Generate a random wind direction.
        wind_direction = generate_wind_direction()

        # Handle missing wind speed.
        if pd.isna(wind_speed):
            wind_speed = 0

        # Convert wind speed into a movement factor.
        # Assumes wind speed is measured in km/h.
        # 20 km/h or higher reaches the maximum factor.
        wind_factor = min(
            max(float(wind_speed) / 20, 0),
            1
        )

        # Calculate air pollution using the previous day's grid.
        air_pollution = calculate_air_pollution(
            air_pollution_state,
            emissions,
            wind_factor,
            wind_direction
        )

        # Remove pollution from water and outside the county.
        air_pollution[~land_mask] = 0

        # Apply rainfall reduction.
        air_pollution = apply_rainfall_reduction(
            air_pollution,
            precipitation
        )

        # Carry today's pollution into the next day.
        air_pollution_state = air_pollution.copy()

        # Save the latest air pollution grid.
        final_air_pollution = air_pollution.copy()

        # Save heatmap data on Days 1, 15, and 30.
        if day in [1, 15, 30]:

            heatmap_snapshots[day] = air_pollution.copy()

        # Calculate daily pollution measurements.
        total_pollution = np.sum(air_pollution)
        maximum_pollution = np.max(air_pollution)
        nonzero_cells = np.count_nonzero(air_pollution)

        # Record daily weather and pollution information.
        daily_results.append({
            "day": day,
            "weather": weather["weather"],
            "temperature_max": weather["temperature_max"],
            "temperature_min": weather["temperature_min"],
            "precipitation": precipitation,
            "wind_speed": wind_speed,
            "wind_direction": wind_direction,
            "wind_factor": wind_factor,
            "rain_reduction": (
                "75%" if pd.notna(precipitation)
                and precipitation > 0 else "None"
            ),
            "air_pollution_total": total_pollution,
            "air_pollution_maximum": maximum_pollution,
            "air_pollution_nonzero_cells": nonzero_cells,
            "water_pollution_total": np.sum(water_pollution)
        })

        # Print daily measurements.
        print(
            f"Day {day} | "
            f"Weather: {weather['weather']} | "
            f"Wind: {wind_speed} | "
            f"Direction: {wind_direction} | "
            f"Rain: {precipitation} | "
            f"Total: {total_pollution:.2f} | "
            f"Maximum: {maximum_pollution:.2f} | "
            f"Nonzero cells: {nonzero_cells}"
        )

    # ======================================
    # 9. SAVE DAILY SIMULATION RESULTS
    # ======================================

    results_df = pd.DataFrame(daily_results)

    results_df.to_csv(
        "daily_pollution_results.csv",
        index=False
    )

    # ======================================
    # 10. SAVE FINAL POLLUTION GRIDS
    # ======================================

    if final_air_pollution is not None:

        np.savetxt(
            "air_pollution_grid.csv",
            final_air_pollution,
            delimiter=","
        )

        np.savetxt(
            "water_pollution_grid.csv",
            water_pollution,
            delimiter=","
        )

    # ======================================
    # 11. CREATE COMPARISON HEATMAPS
    # ======================================

    if heatmap_snapshots:

        # Use one shared color scale for all selected days.
        # This makes the maps directly comparable.
        air_vmax = max(
            np.max(snapshot)
            for snapshot in heatmap_snapshots.values()
        )

        water_vmax = np.max(water_pollution)

        # Prevent a zero color scale.
        air_vmax = max(air_vmax, 1)
        water_vmax = max(water_vmax, 1)

        # Create a heatmap for each selected day.
        for day, snapshot in heatmap_snapshots.items():

            create_pollution_heatmap(
                snapshot,
                water_pollution,
                water_mask,
                day,
                air_vmax,
                water_vmax,
                filename=f"pollution_day_{day}.png"
            )

    return results_df


# ==========================================
# 12. START THE SIMULATION
# ==========================================

if __name__ == "__main__":

    results = run_pollution_simulation(30)

    print("\nDaily Pollution Simulation Results:")

    print(results)
