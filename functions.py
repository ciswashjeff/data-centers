import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt
import matplotlib.animation as ani
import networkx as nx
import weatherGen
import os
# import numexpr as ne

climateData = None

def loadInitialState(filename):
    state = []
    with open(filename) as f:
        for line in f:
            line = line.strip()
            if line == "":
                continue
            row = [int(v) for v in line.split(",")]
            state.append(row)
    return state
    
def loadPowerGrid(edgelist, nodelist):
    powerEdges = pd.read_csv(edgelist)
    powerNodes = pd.read_csv(nodelist).set_index("id")
    PG = nx.from_pandas_edgelist(powerEdges, source="source", target="target", edge_attr=True)
    
    nodes = [n for n in PG.nodes]
    for col in powerNodes:
        listofType = list(powerNodes[col])
        combinedList = dict(zip(nodes, listofType))
        nx.set_node_attributes(PG, combinedList, col)

    return PG
    
def calculateNodePower(PG, attributeTable, ambientMultiplierTable, weatherMultiplierTable, temp, wind, currState):
    """
    Calculate supply and demand for every node in the graph.
    """

    nodePower = {}

    # Check every node in the graph
    for node in PG.nodes:

        # Get the node type
        nodeType = PG.nodes[node]["type"]

        # Look up supply and demand values
        # Returns 0 if the type is not found
        if PG.nodes[node]["status"] == "online":
            if nodeType in ['solar','wind','hydroelectric','nuclear','thermal']:
                supply = attributeTable.at[nodeType, 'baseSupply'] * ne.evaluate(ambientMultiplierTable.at[nodeType, 'temp']) * ne.evaluate(ambientMultiplierTable.at[nodeType, 'wind']) * weatherMultiplierTable.at[nodeType, currState]
                demand = attributeTable.at[nodeType, 'baseDemand'] * ne.evaluate(ambientMultiplierTable.at[nodeType, 'temp']) * ne.evaluate(ambientMultiplierTable.at[nodeType, 'wind']) * weatherMultiplierTable.at[nodeType, currState]
            else:
                supply = attributeTable.at[nodeType, 'baseSupply']
                demand = attributeTable.at[nodeType, 'baseDemand']
        else:
            supply = 0
            demand = 0

        # Store results for this node
        nodePower[node] = {
            "type": nodeType,
            "supply": float(supply),
            "demand": float(demand),
        }
        
    nodePower = pd.DataFrame.from_dict(nodePower, orient='index')

    return nodePower

def nextAvgTemp(currTemp):
    """
    Using the current average temperature for the day this function gives tomorrow's average temperature using a markov chain based on the current climate data.

    Args:
        currTemp (float): Today's current temperature in celsius 

    Returns:
        float: Tomorrow's average temperature in celsius
    
    """
    global climateData

    MKTemp = pd.read_csv("markov_chains/markov_chain_temp.csv", index_col=0)
    currTempCateg = weatherGen.getTempCateg(currTemp)
    currRow = MKTemp.loc[currTempCateg].to_list()

    # If the current row is all 0s because a switch from the currTemp to another temp never occurred
    # find the value in our climate data that is closest to the given value
    if (currRow.count(0) == len(currRow)):
        climateTempMeasurements = climateData["temperature_2m_mean"].to_list()
        climateTempMeasurements.append(currTemp)
        climateTempMeasurements.sort()

        currI = climateTempMeasurements.index(currTemp)

        if (currI == len(climateTempMeasurements) - 1): return nextAvgTemp(climateTempMeasurements[len(climateTempMeasurements) - 2])
        if (currI == 0): return nextAvgTemp(climateTempMeasurements[1])

        return nextAvgTemp(climateTempMeasurements[currI + (1, -1)[abs(currTemp - climateTempMeasurements[currI - 1]) > abs(currTemp - climateTempMeasurements[currI + 1])]])

    nextTempCategIndex = np.random.choice(len(currRow), p=currRow)
    nextTempCateg = weatherGen.tempCategoriesList[nextTempCategIndex]

    if (nextTempCateg == "Extreme Cold"): return random.uniform(-50, -10)

    categBeforeNewCateg = weatherGen.tempCategoriesList[weatherGen.tempCategoriesList.index(nextTempCateg) - 1]

    return np.round(random.uniform(weatherGen.tempCategories[categBeforeNewCateg] + 1, weatherGen.tempCategories[nextTempCateg]), 2)

def nextWeatherState(currState, temperature):
    """
    Gets the weather for tomorrow using today's weather and temperature based on a markov chain calculated from the current climate data.

    Args:
        currState (string): One of 'Clear', 'Raining', 'Storm', 'Snowing', or 'Hail' that best describes the current weather
        temperature (float): The predicted temperature for tomorrow in celsius.

    Returns:
        string: The weather for tomorrow described as 'Clear', 'Raining', 'Storm', 'Snowing', or 'Hail'
    
    """
    MKWeather = pd.read_csv("markov_chains/markov_chain_weather.csv", index_col=0)
    currRow = MKWeather.loc[currState].to_list()

    nextState = None

    # If the current row is all 0s because a switch from the current weather state to another state never occurred
    # give a random weather type that is possible to occur in our climate
    if (currRow.count(0) == len(currRow)):
        possibleWeather = MKWeather.loc[(MKWeather != 0).any(axis=1)].index.to_list()
        nextState = np.random.choice(possibleWeather)

    else:
        nextStateIndex = np.random.choice(len(currRow), p=currRow)
        nextState = MKWeather.keys()[nextStateIndex]

    if (nextState == "Snowing" and temperature > 10): return "Raining"

    return nextState

def nextAvgWindSpeed(currAvgSpeed):
    """
        Using the current average wind speed for the day this function gives tomorrow's average wind speed using a markov chain based on the current climate data.
    
        Args:
            currAvgSpeed (float): Today's current average wind speed in km/h 
    
        Returns:
            float: Tomorrow's average wind speed in km/h
        
        """
    global climateData

    MKWind = pd.read_csv("markov_chains/markov_chain_wind.csv", index_col=0)
    currWindCateg = weatherGen.getWindCateg(currAvgSpeed)
    currRow = MKWind.loc[currWindCateg].to_list()

    # If the current row is all 0s because a switch from the currAvgSpeed to another speed never occurred
    # find the value in our climate data that is closest to the given value
    if (currRow.count(0) == len(currRow)):
        climateWindMeasurements = climateData["wind_speed_10m_mean"].to_list()
        climateWindMeasurements.append(currAvgSpeed)
        climateWindMeasurements.sort()

        currI = climateWindMeasurements.index(currAvgSpeed)

        if (currI == len(climateWindMeasurements) - 1): return nextAvgWindSpeed(climateWindMeasurements[len(climateWindMeasurements) - 2])
        if (currI == 0): return nextAvgWindSpeed(climateWindMeasurements[1])

        return nextAvgWindSpeed(climateWindMeasurements[currI + (1, -1)[abs(currAvgSpeed - climateWindMeasurements[currI - 1]) > abs(currAvgSpeed - climateWindMeasurements[currI + 1])]])

    nextWindCategIndex = np.random.choice(len(currRow), p=currRow)
    nextWindCateg = weatherGen.windCategoriesList[nextWindCategIndex]

    if (nextWindCateg == "Calm"): return random.uniform(0, 1)

    categBeforeNewCateg = weatherGen.windCategoriesList[weatherGen.windCategoriesList.index(nextWindCateg) - 1]

    return np.round(random.uniform(weatherGen.windCategories[categBeforeNewCateg] + 1, weatherGen.windCategories[nextWindCateg]), 2)

def nextWindDir(currWindDir):
    """
    Gets the dominate wind direction for the next hour using the current hour's dominate wind direction based on a markov chain calculated from the current climate data.

    Args:
        currWindDir (string): One of the cardinal or ordinal directions as a string.

    Returns:
        string: The dominate wind direction for the current hour.
    
    """

    MKWindDir = pd.read_csv("markov_chains/markov_chain_windDir.csv", index_col=0)
    currRow = MKWindDir.loc[currWindDir].to_list()

    nextDir = None

    # If the current row is all 0s because a switch from the current weather state to another state never occurred
    # give a random weather type that is possible to occur in our climate
    if (currRow.count(0) == len(currRow)):
        possibleDirs = MKWindDir.loc[(MKWindDir != 0).any(axis=1)].index.to_list()
        nextDir = np.random.choice(possibleDirs)

    else:
        nextDirIndex = np.random.choice(len(currRow), p=currRow)
        nextDir = MKWindDir.keys()[nextDirIndex]

    return nextDir

def initializeWeatherClimate(zipCode, startDate, endDate):
    """
        Generates markov chains for weather, temperature, and wind speed based on the climate of a given location and time period.
        This function stores cached data in markov_chains/cached_climate_data.csv in the event that it is given the same parameters the next time it is called in order to decrease api calls.
        In the event it is called with different parameters than the last time it was called it will generate new cached data.
    
        Args:
            zipCode (string): A US zipcode as a string.
            startDate (string): A date in the format 'yyyy-mm-dd' as a string.
            endDate (string): A date in the format 'yyyy-mm-dd' as a string.
    
        Returns:
            int: returns 0 if successful
        
        """
    global climateData

    # Check if cached data is available and read it
    if os.path.isfile("markov_chains/cached_climate_data.csv"):
        with open("markov_chains/cached_climate_data.csv", "r", encoding="utf-8") as file:
            first_line = file.readline().rstrip("\n")
            data_attributes = first_line.split(":")

            if data_attributes[0] == zipCode and data_attributes[1] == startDate and data_attributes[2] == endDate:
                climateData = pd.read_csv("markov_chains/cached_climate_data.csv", skiprows=1)

                return 0 # Successfully exit the function

    weatherGen.genMKChain_Weather(zipCode, startDate, endDate)
    weatherGen.genMKChain_Wind(zipCode, startDate, endDate)
    weatherGen.genMKChain_Temp(zipCode, startDate, endDate)
    weatherGen.genMKChain_WindDir(zipCode, startDate, endDate)

    climateData = weatherGen.getWeatherData(zipCode, startDate, endDate)

    # Cache data after retrieval for later use
    cached_data_attributes = f"{zipCode}:{startDate}:{endDate}"

    with open("markov_chains/cached_climate_data.csv", 'w', newline='', encoding='utf-8') as f:
        f.write(cached_data_attributes + '\n')
        climateData.to_csv(f)

    return 0 # Successfully exit the function
    
def blackout(PG, importance):
	rankedList = []
	
	for i in importance:
		nodeList = [n for n, attr in PG.nodes(data=True) if attr.get("type") == i and attr.get("status") == "online"]
		if nodeList:
			rankedList.extend(random.sample(nodeList, len(nodeList)))
	PG.nodes[rankedList[0]]['status'] = "offline"