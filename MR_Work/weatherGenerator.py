
#The wind direction is randomly generated with equal probability in each direction. This is an simplified assumption
# Import pandas to read and organize weather data from CSV files.
# Import numpy to generate random weather transitions using probabilities.
import pandas as pd
import numpy as np


# --------------------------------------------------
# 1. WEATHER CATEGORIES
# --------------------------------------------------

# Groups the numerical weather codes from the historical
# weather dataset into five general weather categories.
weatherCodes = {
    "Clear": [0, 1, 2, 3, 45, 48],
    "Raining": [51, 53, 55, 61, 63, 80, 81, 82],
    "Storm": [95, 96, 97, 99, 65],
    "Snowing": [71, 73, 75, 77, 85, 86],
    "Hail": [56, 57, 66, 67]
}


# --------------------------------------------------
# 2. LOAD HISTORICAL WEATHER DATA
# --------------------------------------------------

def loadWeatherData():

    # Reads the historical Washington, PA weather data
    # from the CSV file.
    data = pd.read_csv(
        "../weatherData/sample weather (washington,pa).csv",
        header=1
    )

    # Removes rows that are missing a weather code.
    # Other missing measurements can remain in the dataset.
    data = data.dropna(subset=["weather_code"]).reset_index(drop=True)

    # Converts each numerical weather code into a
    # general weather category using getWeatherCategory().
    data["weather_category"] = data["weather_code"].apply(
        getWeatherCategory
    )

    return data


# --------------------------------------------------
# 3. LOAD THE MARKOV CHAIN
# --------------------------------------------------

def loadWeatherChain():

    # Reads the previously calculated Markov chain.
    # The CSV contains the probability of transitioning
    # from one weather category to another.
    return pd.read_csv(
        "../weatherData/markov_chains/markov_chain_weather.csv",
        index_col=0
    ).astype(float)


# --------------------------------------------------
# 4. CONVERT WEATHER CODES INTO CATEGORIES
# --------------------------------------------------

def getWeatherCategory(code):

    # Checks which weather category contains the given code.
    for category, codes in weatherCodes.items():

        # Returns the matching category.
        if int(code) in codes:
            return category

    # Returns None if the code does not match a category.
    return None


# --------------------------------------------------
# 5. GENERATE THE NEXT WEATHER STATE
# --------------------------------------------------

def nextWeatherState(currState, markovChain):

    # Retrieves the probabilities for the next weather state
    # based on the current weather category.
    probabilities = markovChain.loc[currState].to_numpy(dtype=float)

    # If no transitions were recorded, keep the same weather.
    if probabilities.sum() == 0:
        return currState

    # Ensures the probabilities add up to 1.
    probabilities = probabilities / probabilities.sum()

    # Randomly selects the next weather category using
    # the probabilities calculated by the Markov chain.
    return np.random.choice(
        markovChain.columns.to_numpy(),
        p=probabilities
    )


# --------------------------------------------------
# 6. GENERATE DAILY WEATHER FOR THE SIMULATION
# --------------------------------------------------

def generateDailyWeather(days, startState="Clear"):

    # Loads the Markov chain and historical weather data once.
    markovChain = loadWeatherChain()
    historicalData = loadWeatherData()

    # Establishes the starting weather category.
    currentState = startState

    # Stores the weather information generated for each day.
    weatherHistory = []

    # Repeats the process for the requested number of days.
    for day in range(1, days + 1):

        # Uses the Markov chain to generate the next day's
        # weather category.
        currentState = nextWeatherState(currentState, markovChain)

        # Finds historical weather records that match
        # the newly generated weather category.
        matchingDays = historicalData[
            historicalData["weather_category"] == currentState
        ]

        # Checks whether historical measurements exist
        # for the generated weather category.
        if matchingDays.empty:
            print("No historical data available for:", currentState)
            continue

        # Randomly selects one historical day from the
        # matching weather category.
        selectedWeather = matchingDays.sample(n=1).iloc[0]

        # Saves the generated weather category and its
        # corresponding historical weather measurements.
        weatherHistory.append({
            "day": day,
            "weather": currentState,
            "temperature_max": selectedWeather["temperature_2m_max"],
            "temperature_min": selectedWeather["temperature_2m_min"],
            "precipitation": selectedWeather["precipitation_sum"],
            "snowfall": selectedWeather["snowfall_sum"],
            "wind_speed": selectedWeather["wind_speed_10m_max"],
            "wind_gust": selectedWeather["wind_gusts_10m_max"],
            "sunshine": selectedWeather["sunshine_duration"],
            "precipitation_hours": selectedWeather["precipitation_hours"]
        })

    # Returns all generated daily weather information.
    return weatherHistory


# --------------------------------------------------
# 7. TEST THE WEATHER GENERATOR
# --------------------------------------------------

# Generates 30 simulated days of weather, beginning
# with the Markov chain's Clear weather state.
#weather = generateDailyWeather(30)

# Prints the generated weather information for each day.
#for day in weather:
#    print(day)
