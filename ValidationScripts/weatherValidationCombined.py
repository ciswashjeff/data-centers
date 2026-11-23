
import sys
import os
import random
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ----------------------------------------
# SET UP PROJECT PATH
# ----------------------------------------

project_path = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

sys.path.insert(0, project_path)

# Set working directory to the main project folder
os.chdir(project_path)

import functions as func
import weatherGen


# ----------------------------------------
# INITIALIZE HISTORICAL CLIMATE DATA
# ----------------------------------------

zipCode = "15301"
startDate = "2024-01-01"
endDate = "2025-01-01"

# Make sure the Markov chain folder exists
os.makedirs("markov_chains", exist_ok=True)

print("Loading historical weather data...")

func.initializeWeatherClimate(zipCode, startDate, endDate)

# Retrieve the original historical data
realData = func.climateData.copy()

# Check that historical data loaded
if realData is None or realData.empty:
    raise ValueError("Historical weather data was not loaded.")

print("Historical data loaded:", len(realData), "days")


# ----------------------------------------
# GENERATE SIMULATED WEATHER DATA
# ----------------------------------------

# Use the same number of days as the historical data
steps = len(realData)

# Set random seeds so results can be reproduced
np.random.seed(42)
random.seed(42)

# Starting simulation values
state = "Clear"
temp = 25
wind = 10

# Store simulated information
weatherHistory = []
temperatureHistory = []
windHistory = []

print("Generating Markov chain simulation...")

for i in range(steps):

    # Generate next average temperature
    temp = func.nextAvgTemp(temp)

    # Generate next average wind speed
    wind = func.nextAvgWindSpeed(wind)

    # Generate next weather condition
    state = func.nextWeatherState(state, temp)

    # Save generated values
    weatherHistory.append(state)
    temperatureHistory.append(temp)
    windHistory.append(wind)


# ----------------------------------------
# PREPARE HISTORICAL DATA
# ----------------------------------------

# Historical temperature
realTemperature = realData[
    "temperature_2m_mean"
].dropna().to_numpy()

# Historical wind speed
realWind = realData[
    "wind_speed_10m_mean"
].dropna().to_numpy()

# Historical weather codes
realWeatherCodes = realData[
    "weather_code"
].dropna()


# Convert historical weather codes into
# the exact categories from weatherGen.py

def convertWeatherCode(code):

    code = int(code)

    for category, codes in weatherGen.weatherCodes.items():

        if code in codes:
            return category

    return None


realWeather = realWeatherCodes.apply(convertWeatherCode)
realWeather = realWeather.dropna().to_list()


# ----------------------------------------
# PREPARE SIMULATED DATA
# ----------------------------------------

simTemperature = np.array(temperatureHistory)
simWind = np.array(windHistory)
simWeather = weatherHistory


# ----------------------------------------
# CREATE OUTPUT FOLDER
# ----------------------------------------

outputFolder = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "ValidationOutputs"
)

os.makedirs(outputFolder, exist_ok=True)


# ----------------------------------------
# CREATE SIDE-BY-SIDE GRAPHS
# ----------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(19, 6))


# ========================================
# WEATHER VALIDATION
# ========================================

weatherTypes = list(weatherGen.weatherCodes.keys())

realWeatherCounts = Counter(realWeather)
simWeatherCounts = Counter(simWeather)

# Convert counts into percentages
realWeatherPercent = [
    realWeatherCounts.get(weather, 0) / len(realWeather) * 100
    for weather in weatherTypes
]

simWeatherPercent = [
    simWeatherCounts.get(weather, 0) / len(simWeather) * 100
    for weather in weatherTypes
]

x = np.arange(len(weatherTypes))
width = 0.35

axes[0].bar(
    x - width / 2,
    realWeatherPercent,
    width,
    label="Historical"
)

axes[0].bar(
    x + width / 2,
    simWeatherPercent,
    width,
    label="Markov Chain"
)

axes[0].set_title("Weather Distribution")
axes[0].set_xlabel("Weather Condition")
axes[0].set_ylabel("Percentage of Days")
axes[0].set_xticks(x)
axes[0].set_xticklabels(weatherTypes, rotation=30)
axes[0].legend()


# ========================================
# TEMPERATURE VALIDATION
# ========================================

# Use common bins for both datasets
tempBins = np.histogram_bin_edges(
    np.concatenate([realTemperature, simTemperature]),
    bins=15
)

# Give each dataset percentage-based weights
realTempWeights = np.ones(len(realTemperature)) * (
    100 / len(realTemperature)
)

simTempWeights = np.ones(len(simTemperature)) * (
    100 / len(simTemperature)
)

axes[1].hist(
    realTemperature,
    bins=tempBins,
    weights=realTempWeights,
    histtype="step",
    linewidth=2,
    label="Historical"
)

axes[1].hist(
    simTemperature,
    bins=tempBins,
    weights=simTempWeights,
    histtype="step",
    linewidth=2,
    label="Markov Chain"
)

axes[1].set_title("Temperature Distribution")
axes[1].set_xlabel("Average Temperature (°C)")
axes[1].set_ylabel("Percentage of Days")
axes[1].legend()


# ========================================
# WIND SPEED VALIDATION
# ========================================

windBins = np.histogram_bin_edges(
    np.concatenate([realWind, simWind]),
    bins=15
)

realWindWeights = np.ones(len(realWind)) * (
    100 / len(realWind)
)

simWindWeights = np.ones(len(simWind)) * (
    100 / len(simWind)
)

axes[2].hist(
    realWind,
    bins=windBins,
    weights=realWindWeights,
    histtype="step",
    linewidth=2,
    label="Historical"
)

axes[2].hist(
    simWind,
    bins=windBins,
    weights=simWindWeights,
    histtype="step",
    linewidth=2,
    label="Markov Chain"
)

axes[2].set_title("Wind Speed Distribution")
axes[2].set_xlabel("Average Wind Speed (km/h)")
axes[2].set_ylabel("Percentage of Days")
axes[2].legend()


# ----------------------------------------
# GRAPH CLEAN UP 
# ----------------------------------------

fig, axes = plt.subplots(
    1, 3,
    figsize=(20, 7)
)

fig.patch.set_facecolor("#f8fafc")

# Consistent styling
for ax in axes:
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#dddddd")
    ax.spines["bottom"].set_color("#dddddd")
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.set_axisbelow(True)


# ========================================
# WEATHER VALIDATION - BLUE AND ORANGE
# ========================================

weatherTypes = list(weatherGen.weatherCodes.keys())

realWeatherCounts = Counter(realWeather)
simWeatherCounts = Counter(simWeather)

realWeatherPercent = [
    realWeatherCounts.get(weather, 0) / len(realWeather) * 100
    for weather in weatherTypes
]

simWeatherPercent = [
    simWeatherCounts.get(weather, 0) / len(simWeather) * 100
    for weather in weatherTypes
]

x = np.arange(len(weatherTypes))
width = 0.36

axes[0].bar(
    x - width / 2,
    realWeatherPercent,
    width,
    label="Historical",
    color="#3b82f6",
    edgecolor="white",
    linewidth=0.8
)

axes[0].bar(
    x + width / 2,
    simWeatherPercent,
    width,
    label="Markov Chain",
    color="#f59e0b",
    edgecolor="white",
    linewidth=0.8
)

axes[0].set_title(
    "Weather Distribution",
    fontsize=14,
    fontweight="bold",
    pad=15
)

axes[0].set_ylabel("Percentage of Days (%)")
axes[0].set_xlabel("Weather Condition")
axes[0].set_xticks(x)
axes[0].set_xticklabels(weatherTypes, rotation=25, ha="right")
axes[0].legend(frameon=False)


# ========================================
# TEMPERATURE VALIDATION - GREEN AND TEAL
# ========================================

tempBins = np.histogram_bin_edges(
    np.concatenate([realTemperature, simTemperature]),
    bins=15
)

realTempWeights = np.ones(len(realTemperature)) * (
    100 / len(realTemperature)
)

simTempWeights = np.ones(len(simTemperature)) * (
    100 / len(simTemperature)
)

axes[1].hist(
    realTemperature,
    bins=tempBins,
    weights=realTempWeights,
    color="#16a34a",
    alpha=0.45,
    label="Historical",
    edgecolor="#166534"
)

axes[1].hist(
    simTemperature,
    bins=tempBins,
    weights=simTempWeights,
    color="#06b6d4",
    alpha=0.50,
    label="Markov Chain",
    edgecolor="#0e7490"
)

axes[1].set_title(
    "Temperature Distribution",
    fontsize=14,
    fontweight="bold",
    pad=15
)

axes[1].set_xlabel("Average Temperature (°C)")
axes[1].set_ylabel("Percentage of Days (%)")
axes[1].legend(frameon=False)


# ========================================
# WIND VALIDATION - PURPLE AND PINK
# ========================================

windBins = np.histogram_bin_edges(
    np.concatenate([realWind, simWind]),
    bins=15
)

realWindWeights = np.ones(len(realWind)) * (
    100 / len(realWind)
)

simWindWeights = np.ones(len(simWind)) * (
    100 / len(simWind)
)

axes[2].hist(
    realWind,
    bins=windBins,
    weights=realWindWeights,
    color="#8b5cf6",
    alpha=0.45,
    label="Historical",
    edgecolor="#6d28d9"
)

axes[2].hist(
    simWind,
    bins=windBins,
    weights=simWindWeights,
    color="#ec4899",
    alpha=0.50,
    label="Markov Chain",
    edgecolor="#be185d"
)

axes[2].set_title(
    "Wind Speed Distribution",
    fontsize=14,
    fontweight="bold",
    pad=15
)

axes[2].set_xlabel("Average Wind Speed (km/h)")
axes[2].set_ylabel("Percentage of Days (%)")
axes[2].legend(frameon=False)


# ========================================
# FINALIZE AND SAVE GRAPHS
# ========================================

fig.suptitle(
    "Historical vs. Markov Chain Weather Validation",
    fontsize=18,
    fontweight="bold",
    y=1.02
)

plt.tight_layout(pad=3)

graphPath = os.path.join(
    outputFolder,
    "weather_validation.png"
)

plt.savefig(
    graphPath,
    dpi=300,
    bbox_inches="tight",
    facecolor=fig.get_facecolor()
)

plt.show()

plt.close(fig)

print("\nValidation graph saved to:", graphPath)

