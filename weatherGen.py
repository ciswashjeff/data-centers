# Data retrieved from https://weatherarchive.app

import pandas as pd
import numpy as np

weatherCodes = {
    "Clear": [0, 1, 2, 3, 45, 48],
    "Raining": [51, 53, 55, 61, 63, 80, 81, 82],
    "Storm": [95, 96, 97, 99, 65],
    "Snowing": [71, 73, 75, 77, 85, 86],
    "Hail": [56, 57, 66, 67]
}

def genMKChain_Weather():
    data = pd.read_csv("weatherData/sample weather (washington,pa).csv", header=1)
    data = data.dropna().reset_index()

    data_dict = {"Clear": [], "Raining": [], "Storm": [], "Snowing": [], "Hail": []}

    print(data)

    for i in range(0, len(data) - 1):
        weatherCode = ""
        for code in weatherCodes.keys():
            if data["weather_code"][i] in weatherCodes[code]:
                weatherCode = code
                break

        data_dict[weatherCode].append(data["weather_code"][i + 1])


    # Each index represents the current state while each column represents the next state
    # The chance to go from one state to the next is represented by going from the index to the column

    states = weatherCodes.keys()
    markov_df = pd.DataFrame(index=states, columns=states)


    for state in states:
        for next_state in states:
            currArray = data_dict[state]

            next_state_occur = 0 # Number of times the next_state occurs in the current array

            for i in currArray:
                if i in weatherCodes[next_state]: next_state_occur += 1

            calcChance = 0 # The calculated chance of switching from the current state to the next state
            if (len(currArray) != 0): # Avoid divide by zero error
                calcChance = next_state_occur / len(currArray)

            print("Chance of going from", state, "to", next_state + ": " + str(calcChance))
            markov_df.at[state, next_state] = calcChance

    print(markov_df)

    markov_df.to_csv("weatherData/markov_chains/markov_chain_weather.csv")

# Takes an input of the current weather state of the simulation and returns
# a new weather state that is randomly selected using the markov_chain_weather
# probabilities.
def nextWeatherState(currState):
    MKWeather = pd.read_csv("weatherData/markov_chains/markov_chain_weather.csv", index_col=0)
    currRow = MKWeather.loc[currState].to_list()

    nextState = np.random.choice(len(currRow), p=currRow)

    return MKWeather.keys()[nextState]

for i in range(0, 100):
    print(nextWeatherState("Clear"))