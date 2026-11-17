# Data retrieved from https://weatherarchive.app

import pandas as pd
import numpy as np
import requests
import random

weatherCodes = {
    "Clear": [0, 1, 2, 3, 45, 48],
    "Raining": [51, 53, 55, 61, 63, 80, 81, 82],
    "Storm": [95, 96, 97, 99, 65],
    "Snowing": [71, 73, 75, 77, 85, 86],
    "Hail": [56, 57, 66, 67]
}

# Categorizes wind speed by km/h. Value represents the
# maximum value (inclusive) for that category. Categories are ordered in
# ascending order. All values after 118 will be categorized as a hurricane.
windCategories = {
    "Calm" : 1,
    "Light Air": 5,
    "Light Breeze": 11,
    "Gentle Breeze": 19,
    "Moderate Breeze" : 28,
    "Fresh Breeze" : 38,
    "Strong Breeze" : 49,
    "Near Gale" : 61,
    "Gale" : 74,
    "Strong Gale" : 88,
    "Storm" : 102,
    "Violent Storm" : 117,
    "Hurricane" : 118
}

tempCategories = {
    "Extreme" : -10,
    "Freezing" : 0,
    "Cold" : 10,
    "Cool": 17,
    "Mild" : 24,
    "Warm" : 30,
    "Hot" : 37,
    "Extreme Heat" : 38
}

weatherCodesList = list(weatherCodes.keys())
windCategoriesList = list(windCategories.keys())


def getWeatherData(zip_code, start_date, end_date):

    # Step 1: Convert ZIP code into coordinates
    geo_url = "https://geocoding-api.open-meteo.com/v1/search"

    geo_params = {
        "name": zip_code,
        "count": 10,
        "language": "en",
        "format": "json"
    }

    geo_response = requests.get(geo_url, params=geo_params)
    geo_response.raise_for_status()

    locations = geo_response.json().get("results", [])

    location = next(
        (loc for loc in locations
         if loc.get("country_code") == "US"
         and zip_code in loc.get("postcodes", [])),
        None
    )

    if location is None:
        raise ValueError("ZIP code not found")

    latitude = location["latitude"]
    longitude = location["longitude"]

    # Step 2: Retrieve daily historical weather
    weather_url = "https://archive-api.open-meteo.com/v1/archive"

    weather_params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,

        "daily": [
            "weather_code",
            "temperature_2m_mean",
            "temperature_2m_max",
            "temperature_2m_min",
            "wind_speed_10m_mean",
            "wind_speed_10m_max",
        ],

        "timezone": "America/New_York",
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh"
    }

    weather_response = requests.get(
        weather_url,
        params=weather_params
    )

    weather_response.raise_for_status()

    weather_data = weather_response.json()

    # Step 3: Convert results into DataFrame
    df = pd.DataFrame(weather_data["daily"])

    return df


# Output: Generates a file markov_chain_weather.csv which gives the chance of a specific weather type for a given location during a given period of time
# Inputs: 
#   zipCode: The zip code for the area of interest given as a string
#   startTime, endTime: start and end date of data collection given as a string in yyyy-mm-dd format
def genMKChain_Weather(zipCode, startDate, endDate):
    data = getWeatherData(zipCode, startDate, endDate)

    data_dict = {"Clear": [], "Raining": [], "Storm": [], "Snowing": [], "Hail": []}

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

            # print("Chance of going from", state, "to", next_state + ": " + str(calcChance))
            markov_df.at[state, next_state] = calcChance

    # print(markov_df)

    markov_df.to_csv("markov_chains/markov_chain_weather.csv")

# Output: Generates a file markov_chain_wind.csv which gives the chance of changing to a different wind category for a given location during a given period of time
# Inputs: 
#   zipCode: The zip code for the area of interest given as a string
#   startTime, endTime: start and end date of data collection given as a string in yyyy-mm-dd format
def genMKChain_Wind(zipCode, startDate, endDate):
    data = getWeatherData(zipCode, startDate, endDate)

    data_dict = {}
    for categ in windCategories:
        data_dict[categ] = []

    for i in range(0, len(data) - 1):
        windCateg = getWindCateg(data["wind_speed_10m_mean"][i])

        data_dict[windCateg].append(data["wind_speed_10m_mean"][i + 1])


    # Each index represents the current state while each column represents the next state
    # The chance to go from one state to the next is represented by going from the index to the column

    states = windCategories.keys()
    markov_df = pd.DataFrame(index=states, columns=states)


    for state in states:
        for next_state in states:
            currArray = data_dict[state]

            next_state_occur = 0 # Number of times the next_state occurs in the current array

            for i in currArray:
                if getWindCateg(i) == next_state: next_state_occur += 1

            calcChance = 0 # The calculated chance of switching from the current state to the next state
            if (len(currArray) != 0): # Avoid divide by zero error
                calcChance = next_state_occur / len(currArray)

            # print("Chance of going from", state, "to", next_state + ": " + str(calcChance))
            markov_df.at[state, next_state] = calcChance

    # print(markov_df)

    markov_df.to_csv("markov_chains/markov_chain_wind.csv")

def genMKChain_Temp(zipCode, startDate, endDate):
    data = getWeatherData(zipCode, startDate, endDate)
    
    data_dict = {}
    for categ in tempCategories:
        data_dict[categ] = []

    for i in range(0, len(data) - 1):
        windCateg = getWindCateg(data["wind_speed_10m_mean"][i])

        data_dict[windCateg].append(data["wind_speed_10m_mean"][i + 1])


    # Each index represents the current state while each column represents the next state
    # The chance to go from one state to the next is represented by going from the index to the column

    states = windCategories.keys()
    markov_df = pd.DataFrame(index=states, columns=states)


    for state in states:
        for next_state in states:
            currArray = data_dict[state]

            next_state_occur = 0 # Number of times the next_state occurs in the current array

            for i in currArray:
                if getWindCateg(i) == next_state: next_state_occur += 1

            calcChance = 0 # The calculated chance of switching from the current state to the next state
            if (len(currArray) != 0): # Avoid divide by zero error
                calcChance = next_state_occur / len(currArray)

            # print("Chance of going from", state, "to", next_state + ": " + str(calcChance))
            markov_df.at[state, next_state] = calcChance

    # print(markov_df)

    markov_df.to_csv("markov_chains/markov_chain_wind.csv")


# Takes an input of the current weather state as well as temperature (C) of the simulation and returns
# a new weather state that is randomly selected using the markov_chain_weather
# probabilities.
def nextWeatherState(currState, temperature):
    MKWeather = pd.read_csv("markov_chains/markov_chain_weather.csv", index_col=0)
    currRow = MKWeather.loc[currState].to_list()

    nextStateIndex = np.random.choice(len(currRow), p=currRow)
    nextState = MKWeather.keys()[nextStateIndex]

    if (nextState == "Snowing" and temperature > 10): return "Raining"

    return nextState

# Takes a wind speed in km/h and returns what category it falls in given by the windCategories dictionary.
def getWindCateg(windSpeed):
    for categ in windCategories:
        if (windSpeed <= windCategories[categ]):
            return categ

    return "Hurricane"

# Takes the temperature in celsius and returns what category it falls in given by the tempCategories dictionary.
def getTempCateg(temp):
    for categ in tempCategories:
        if (temp <= tempCategories[categ]):
            return categ

    return "Extreme Heat"

def nextAvgWindSpeed(currAvgSpeed):
    MKWind = pd.read_csv("markov_chains/markov_chain_wind.csv", index_col=0)
    currWindCateg = getWindCateg(currAvgSpeed)
    currRow = MKWind.loc[currWindCateg].to_list()

    nextWindCategIndex = np.random.choice(len(currRow), p=currRow)
    nextWindCateg = windCategoriesList[nextWindCategIndex]

    if (nextWindCateg == "Calm"): return random.uniform(0, 1)

    categBeforeNewCateg = windCategoriesList[windCategoriesList.index(nextWindCateg) - 1]

    return np.round(random.uniform(windCategories[categBeforeNewCateg] + 1, windCategories[nextWindCateg]), 2)

# Initializes the markov chains for the climate at a certain zipcode in the US during a given time period in the yyyy-mm-dd format.
def initializeWeatherClimate(zipCode, startDate, endDate):
    genMKChain_Weather(zipCode, startDate, endDate)
    genMKChain_Wind(zipCode, startDate, endDate)

