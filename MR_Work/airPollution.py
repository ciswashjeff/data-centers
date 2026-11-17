
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from weatherGenerator import generateDailyWeather

# -----------------------------------------
# 1. GENERATE WIND DIRECTION
# -----------------------------------------

def generate_wind_direction():

    # The current weather generator does not
    # provide wind direction, so choose one
    # randomly for each simulated day.

    return np.random.choice(["N", "S", "E", "W"])


# -----------------------------------------
# 2. MOVE AIR POLLUTION
# -----------------------------------------

def calculate_air_pollution(previous_pollution,
                            emissions,
                            wind_speed,
                            wind_direction):

    # Retain 90% of the previous day's pollution.
    remaining_pollution = previous_pollution * 0.90

    # Add emissions from infrastructure.
    current_pollution = remaining_pollution + emissions

    # Determine how strongly wind moves pollution.
    wind_factor = np.clip(wind_speed / 20, 0, 1)

    # Calculate the percentage of pollution moved.
    movement_fraction = 0.25 * wind_factor

    # Keep the portion that does not move.
    stationary_pollution = (
        current_pollution * (1 - movement_fraction)
    )

    # Create a grid for pollution moved by wind.
    shifted_pollution = np.zeros_like(current_pollution)

    # Move pollution one grid cell based on wind.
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

    # Combine stationary and shifted pollution.
    air_pollution = stationary_pollution + shifted_pollution

    return air_pollution


# -----------------------------------------
# 3. APPLY RAINFALL REDUCTION
# -----------------------------------------

def apply_rainfall_reduction(air_pollution, precipitation):

    # Rainfall removes 25% of air pollution.
    if precipitation > 0:
        air_pollution = air_pollution * 0.75

    return air_pollution


# -----------------------------------------
# 4. CONNECT AIR POLLUTION TO WEATHER
# -----------------------------------------

def simulate_air_pollution(emissions_grid,
                           land_mask,
                           weather_history):

    # Create an empty pollution grid.
    air_pollution = np.zeros_like(
        emissions_grid,
        dtype=float
    )

    # Store pollution grids for each simulated day.
    daily_pollution = []

    # Process each day's generated weather.
    for weather in weather_history:

        # Get weather information.
        wind_speed = weather["wind_speed"]
        precipitation = weather["precipitation"]

        # Generate a wind direction.
        wind_direction = generate_wind_direction()

        # Calculate pollution movement.
        air_pollution = calculate_air_pollution(
            air_pollution,
            emissions_grid,
            wind_speed,
            wind_direction
        )

        # Apply rainfall reduction.
        air_pollution = apply_rainfall_reduction(
            air_pollution,
            precipitation
        )

        # Remove pollution outside the county's land grid.
        air_pollution[~land_mask] = 0

        # Save this day's pollution grid.
        daily_pollution.append(air_pollution.copy())

        # Display daily results.
        print(
            f"Day {weather['day']}: "
            f"Weather = {weather['weather']}, "
            f"Wind = {wind_speed}, "
            f"Direction = {wind_direction}, "
            f"Rain = {precipitation}, "
            f"Total Air Pollution = {air_pollution.sum():.2f}"
        )

    return daily_pollution, air_pollution


# -----------------------------------------
# 5. TEST AIR POLLUTION SIMULATION
# -----------------------------------------

if __name__ == "__main__":

    # Create a sample 10 x 10 grid.
    grid_shape = (10, 10)

    # Create a land mask.
    land_mask = np.ones(grid_shape, dtype=bool)

    # Create an empty emissions grid.
    emissions_grid = np.zeros(grid_shape)

    # Add sample infrastructure emissions.
    emissions_grid[2, 3] = 100   # Data Center
    emissions_grid[5, 6] = 150   # Power Plant
    emissions_grid[7, 2] = 20    # Substation

    # Create five days of sample weather.
    weather_history = [
        {
            "day": 1,
            "weather": "Clear",
            "wind_speed": 5,
            "precipitation": 0
        },
        {
            "day": 2,
            "weather": "Raining",
            "wind_speed": 10,
            "precipitation": 5
        },
        {
            "day": 3,
            "weather": "Clear",
            "wind_speed": 15,
            "precipitation": 0
        },
        {
            "day": 4,
            "weather": "Storm",
            "wind_speed": 25,
            "precipitation": 12
        },
        {
            "day": 5,
            "weather": "Clear",
            "wind_speed": 8,
            "precipitation": 0
        }
    ]

    # Run the test simulation.
    daily_pollution, final_pollution = simulate_air_pollution(
        emissions_grid,
        land_mask,
        weather_history
    )

    # Display final results.
    print("\nAir Pollution Test Complete!")

    print("Final Pollution Grid:")
    print(final_pollution)

    print("Total Pollution:", final_pollution.sum())

    # Save the final pollution grid.
    np.savetxt(
        "test_air_pollution.csv",
        final_pollution,
        delimiter=","
    )

    print("Saved test_air_pollution.csv")


# -----------------------------------------
# 6. LOAD THE WASHINGTON COUNTY GRID
# -----------------------------------------

def load_land_grid():

    # Load the waterway grid.
    data = pd.read_csv("waterway_grid.csv")

    # Convert the grid values into numbers.
    data = data.apply(pd.to_numeric, errors="coerce")

    # Remove any rows or columns that are completely empty.
    data = data.dropna(axis=0, how="all")
    data = data.dropna(axis=1, how="all")

    # Check for unexpected text or missing values.
    if data.isna().any().any():
        raise ValueError(
            "The waterway grid contains text or missing values. "
            "Check waterway_grid.csv."
        )

    return data.to_numpy(dtype=int)
# -----------------------------------------
# 7. LOAD INFRASTRUCTURE LOCATIONS
# -----------------------------------------

def load_infrastructure():

    return pd.read_csv("infrastructure_locations.csv")


# -----------------------------------------
# 8. CREATE THE EMISSIONS GRID
# -----------------------------------------

def create_emissions_grid(grid_shape, infrastructure):

    emissions_grid = np.zeros(grid_shape)

    # Example pollution index values.
    pollution_levels = {
        "Data Center": 100,
        "Power Plant": 150,
        "Substation": 20
    }

    for _, facility in infrastructure.iterrows():

        # Convert saved coordinates to Python indexes.
        row = int(facility["row"]) - 1
        col = int(facility["col"]) - 1

        facility_type = facility["type"]

        # Add emissions at the facility location.
        emissions_grid[row, col] += pollution_levels[facility_type]

    return emissions_grid

print("\nAIR POLLUTION GRID INFORMATION")

print("Minimum:", np.min(final_pollution))
print("Maximum:", np.max(final_pollution))
print("Average:", np.mean(final_pollution))
print("Number of unique values:", len(np.unique(final_pollution)))

# -----------------------------------------
# 9. CREATE THE AIR POLLUTION HEATMAP
# -----------------------------------------

def create_air_heatmap(
    land_mask,
    pollution_grid,
    infrastructure
):

    # Only display pollution on land cells.
    display_grid = np.where(
        land_mask,
        pollution_grid,
        np.nan
    )

    plt.figure(figsize=(12, 9))

    # Use a red color scale for air pollution.
    plt.imshow(
        display_grid,
        cmap="Reds",
        origin="upper",
        vmin=0,
        vmax=np.percentile(pollution_grid[land_mask], 95)
    )
    

    plt.colorbar(label="Air Pollution Index")

    # Display infrastructure locations.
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

    plt.title("Washington County Air Pollution Heatmap")

    plt.xlabel("Grid Columns")
    plt.ylabel("Grid Rows")

    plt.legend()

    plt.tight_layout()

    # Save the heatmap as a PNG image.
    plt.savefig(
        "air_pollution_heatmap.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    plt.close()



# -----------------------------------------
# SAMPLE WEATHER FOR TESTING
# -----------------------------------------

def generate_sample_weather(days):

    sample_weather = [
        {
            "weather": "Clear",
            "wind_speed": 15,
            "precipitation": 5
        },
        {
            "weather": "Raining",
            "wind_speed": 10,
            "precipitation": 10
        },
        {
            "weather": "Clear",
            "wind_speed": 15,
            "precipitation": 0
        },
        {
            "weather": "Storm",
            "wind_speed": 25,
            "precipitation": 1
        },
        {
            "weather": "Snowing",
            "wind_speed": 8,
            "precipitation": 2
        }
    ]

    weather_history = []

    for day in range(days):

        weather = sample_weather[day % len(sample_weather)].copy()

        weather["day"] = day + 1

        weather_history.append(weather)

    return weather_history


# -----------------------------------------
# 10. RUN THE AIR POLLUTION SIMULATION
# -----------------------------------------

def run_air_pollution_simulation(days=5):

    # Load the county grid.
    land_grid = load_land_grid()

    # Identify land cells.
    land_mask = land_grid == 0

    # Load infrastructure.
    infrastructure = load_infrastructure()

    # Create emissions from infrastructure.
    emissions_grid = create_emissions_grid(
        land_grid.shape,
        infrastructure
    )

    # Remove emissions outside land cells.
    emissions_grid[~land_mask] = 0

    # Generate weather.
    weather_history = generate_sample_weather(days)

    # Run the weather-connected air pollution simulation.
    daily_pollution, final_pollution = simulate_air_pollution(
        emissions_grid,
        land_mask,
        weather_history
    )

    # Save the final pollution grid.
    pd.DataFrame(final_pollution).to_csv(
        "air_pollution_grid.csv",
        index=False
    )

    # Create the final heatmap.
    create_air_heatmap(
        land_mask,
        final_pollution,
        infrastructure
    )

    print("\nAir Pollution Simulation Complete!")

    print("Saved air_pollution_grid.csv")
    print("Saved air_pollution_heatmap.png")


# -----------------------------------------
# 11. START THE SIMULATION
# -----------------------------------------

if __name__ == "__main__":

    run_air_pollution_simulation(days=5)
