from grid import loadInitialState, displayGrid
from weatherGenerator import simulateWeather

# Load Washington County grid
state = loadInitialState(
    "EnviroGrid samples/Washington County 125/suburban&urban/0.3_mile_A_minus1.csv"
)

# Display the grid
displayGrid(state)

# Run a 30-day weather simulation
weatherHistory = simulateWeather("Clear", 30)

# Display daily weather
for day in weatherHistory:
    print(day)