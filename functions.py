import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt
import matplotlib.animation as ani
import networkx as nx
import weatherGen
import os
import numexpr as ne
import geopandas as gpd
from math import floor

# Stores the climate data used by the weather Markov chains.
# This is initialized when initializeWeatherClimate() is called.
climateData = None


# ---------------------------------------------------------
# INITIALIZATION AND POWER GRID FUNCTIONS
# ---------------------------------------------------------

def loadInitialState(filename):
    """
    Reads the initial grid state from a CSV-style text file.

    Each line represents one row of the grid.
    Values are converted to integers and stored in a 2D list.
    """
    state = []
    with open(filename) as f:
        for line in f:
            line = line.strip()

            # Ignore empty lines.
            if line == "":
                continue

            # Convert comma-separated values into integers.
            row = [int(v) for v in line.split(",")]
            state.append(row)

    return state


def loadPowerGrid(edgelist, nodelist):
    """
    Loads the power network from edge and node CSV files.

    The edge file defines connections between power network nodes.
    The node file contains information such as node type, status,
    voltage, and other attributes.

    Node attributes are assigned using node IDs rather than relying
    on the order in which nodes appear in the edge list.
    """

    powerEdges = pd.read_csv(edgelist)
    powerNodes = pd.read_csv(nodelist).set_index("id")

    # Create a NetworkX graph using the source and target columns.
    PG = nx.from_pandas_edgelist(
        powerEdges,
        source="source",
        target="target",
        edge_attr=None
    )

    print(powerNodes)

    # Add every node from the node file.
    # This also preserves nodes that do not appear in any edge.
    PG.add_nodes_from(powerNodes.index)

    # Assign each node attribute using its actual node ID.
    # This prevents attributes from being assigned to the wrong nodes
    # because of differences in CSV ordering.
    for col in powerNodes:
        nx.set_node_attributes(PG, powerNodes[col].to_dict(), col)

    return PG


def calculateNodePower(PG, attributeTable, ambientMultiplierTable,
                       weatherMultiplierTable, temp, wind, currState):
    """
    Calculates the electrical supply and demand for every node.

    Generator output can be affected by temperature, wind, and weather.
    Nodes that are offline have zero supply and demand.

    Returns a DataFrame containing:
        type: Node category
        supply: Electrical power supplied in watts
        demand: Electrical power consumed in watts
    """

    nodePower = {}

    # Calculate power values for every node in the graph.
    for node in PG.nodes:

        # Retrieve the node's category.
        nodeType = PG.nodes[node]["type"]

        # Only online nodes can produce or consume power.
        if PG.nodes[node]["status"] == "online":

            # These generator types have weather-dependent output.
            if nodeType in [
                "solar", "wind", "hydroelectric",
                "nuclear", "thermal", "coal", "gas"
            ]:

                # Base supply and demand are adjusted using:
                # 1. Temperature multiplier
                # 2. Wind multiplier
                # 3. Current weather-state multiplier
                supply = (
                    attributeTable.at[nodeType, 'baseSupply']
                    * ne.evaluate(ambientMultiplierTable.at[nodeType, 'temp'])
                    * ne.evaluate(ambientMultiplierTable.at[nodeType, 'wind'])
                    * weatherMultiplierTable.at[nodeType, currState]
                )

                demand = (
                    attributeTable.at[nodeType, 'baseDemand']
                    * ne.evaluate(ambientMultiplierTable.at[nodeType, 'temp'])
                    * ne.evaluate(ambientMultiplierTable.at[nodeType, 'wind'])
                    * weatherMultiplierTable.at[nodeType, currState]
                )
            elif nodeType in ['urban', 'suburban']:
                supply = attributeTable.at[nodeType, 'baseSupply']
                demand = attributeTable.at[nodeType, 'baseDemand']*int(PG.nodes[node]["size"])
            else:
                # Other nodes use their base supply and demand.
                supply = attributeTable.at[nodeType, 'baseSupply']
                demand = attributeTable.at[nodeType, 'baseDemand']

        else:
            # Offline nodes cannot generate or consume modeled power.
            supply = 0
            demand = 0

        # Store the calculated values for this node.
        nodePower[node] = {
            "type": nodeType,
            "supply": float(supply),
            "demand": float(demand),
        }

    # Convert the dictionary into a DataFrame for easier processing.
    nodePower = pd.DataFrame.from_dict(nodePower, orient='index')

    return nodePower


# ---------------------------------------------------------
# WEATHER AND CLIMATE FUNCTIONS
# ---------------------------------------------------------

def nextAvgTemp(currTemp):
    """
    Predicts tomorrow's average temperature using a temperature
    Markov chain.

    If the current temperature category has no recorded transitions,
    the function finds a nearby temperature in the climate dataset
    and retries using that temperature.
    """

    global climateData

    # Load the temperature transition probability matrix.
    MKTemp = pd.read_csv(
        "markov_chains/markov_chain_temp.csv",
        index_col=0
    )

    # Determine the category containing the current temperature.
    currTempCateg = weatherGen.getTempCateg(currTemp)

    # Retrieve the probabilities of transitioning to other categories.
    currRow = MKTemp.loc[currTempCateg].to_list()

    # Handle temperature categories with no recorded transitions.
    if (currRow.count(0) == len(currRow)):

        climateTempMeasurements = climateData[
            "temperature_2m_mean"
        ].to_list()

        # Include the current temperature when finding the closest value.
        climateTempMeasurements.append(currTemp)
        climateTempMeasurements.sort()

        currI = climateTempMeasurements.index(currTemp)

        # If the current value is at either end, use its nearest neighbor.
        if (currI == len(climateTempMeasurements) - 1):
            return nextAvgTemp(
                climateTempMeasurements[len(climateTempMeasurements) - 2]
            )

        if (currI == 0):
            return nextAvgTemp(climateTempMeasurements[1])

        # Select whichever neighboring measurement is closer.
        return nextAvgTemp(
            climateTempMeasurements[
                currI + (
                    1, -1
                )[
                    abs(currTemp - climateTempMeasurements[currI - 1])
                    > abs(currTemp - climateTempMeasurements[currI + 1])
                ]
            ]
        )

    # Randomly select the next temperature category using
    # the transition probabilities from the Markov chain.
    nextTempCategIndex = np.random.choice(
        len(currRow),
        p=currRow
    )

    nextTempCateg = weatherGen.tempCategoriesList[nextTempCategIndex]

    # Extreme cold temperatures are generated separately.
    if (nextTempCateg == "Extreme Cold"):
        return random.uniform(-50, -10)

    # Find the category immediately below the selected category.
    categBeforeNewCateg = weatherGen.tempCategoriesList[
        weatherGen.tempCategoriesList.index(nextTempCateg) - 1
    ]

    # Generate a random temperature within the selected category.
    return np.round(
        random.uniform(
            weatherGen.tempCategories[categBeforeNewCateg] + 1,
            weatherGen.tempCategories[nextTempCateg]
        ),
        2
    )


def nextWeatherState(currState, temperature):
    """
    Predicts the next day's weather using a weather Markov chain.

    The next weather state depends on the current weather state.
    Snowing is changed to raining if the predicted temperature
    is above 10 degrees Celsius.
    """

    MKWeather = pd.read_csv(
        "markov_chains/markov_chain_weather.csv",
        index_col=0
    )

    # Retrieve transition probabilities for the current weather.
    currRow = MKWeather.loc[currState].to_list()

    nextState = None

    # If no transitions were recorded for this state,
    # randomly select a weather state that has possible transitions.
    if (currRow.count(0) == len(currRow)):
        possibleWeather = MKWeather.loc[
            (MKWeather != 0).any(axis=1)
        ].index.to_list()

        nextState = np.random.choice(possibleWeather)

    else:
        # Select the next state using the transition probabilities.
        nextStateIndex = np.random.choice(
            len(currRow),
            p=currRow
        )

        nextState = MKWeather.keys()[nextStateIndex]

    # Snow cannot occur under the model's warm-temperature assumption.
    if (nextState == "Snowing" and temperature > 10):
        return "Raining"

    return nextState


def nextAvgWindSpeed(currAvgSpeed):
    """
    Predicts the next day's average wind speed using a wind-speed
    Markov chain.

    If the current wind category has no recorded transitions,
    the function finds a nearby measurement in the climate dataset
    and retries using that measurement.
    """

    global climateData

    MKWind = pd.read_csv(
        "markov_chains/markov_chain_wind.csv",
        index_col=0
    )

    # Determine the category containing the current wind speed.
    currWindCateg = weatherGen.getWindCateg(currAvgSpeed)

    # Retrieve the transition probabilities for this category.
    currRow = MKWind.loc[currWindCateg].to_list()

    # Handle categories without recorded transitions.
    if (currRow.count(0) == len(currRow)):

        climateWindMeasurements = climateData[
            "wind_speed_10m_mean"
        ].to_list()

        climateWindMeasurements.append(currAvgSpeed)
        climateWindMeasurements.sort()

        currI = climateWindMeasurements.index(currAvgSpeed)

        # Use the closest neighboring measurement if at an endpoint.
        if (currI == len(climateWindMeasurements) - 1):
            return nextAvgWindSpeed(
                climateWindMeasurements[len(climateWindMeasurements) - 2]
            )

        if (currI == 0):
            return nextAvgWindSpeed(climateWindMeasurements[1])

        # Retry using the closer of the two neighboring measurements.
        return nextAvgWindSpeed(
            climateWindMeasurements[
                currI + (
                    1, -1
                )[
                    abs(
                        currAvgSpeed - climateWindMeasurements[currI - 1]
                    )
                    > abs(
                        currAvgSpeed - climateWindMeasurements[currI + 1]
                    )
                ]
            ]
        )

    # Select the next wind category based on transition probabilities.
    nextWindCategIndex = np.random.choice(
        len(currRow),
        p=currRow
    )

    nextWindCateg = weatherGen.windCategoriesList[nextWindCategIndex]

    # Calm wind is represented by a random speed between 0 and 1 km/h.
    if (nextWindCateg == "Calm"):
        return random.uniform(0, 1)

    # Find the category immediately below the selected category.
    categBeforeNewCateg = weatherGen.windCategoriesList[
        weatherGen.windCategoriesList.index(nextWindCateg) - 1
    ]

    # Generate a random speed within the selected category.
    return np.round(
        random.uniform(
            weatherGen.windCategories[categBeforeNewCateg] + 1,
            weatherGen.windCategories[nextWindCateg]
        ),
        2
    )


def nextWindDir(currWindDir):
    """
    Predicts the next hourly wind direction using a wind-direction
    Markov chain.

    Wind directions use meteorological convention:
    the direction represents where the wind comes FROM.
    """

    MKWindDir = pd.read_csv(
        "markov_chains/markov_chain_windDir.csv",
        index_col=0
    )

    # Retrieve the transition probabilities for the current direction.
    currRow = MKWindDir.loc[currWindDir].to_list()

    nextDir = None

    # If no transitions were recorded, select a direction
    # that has at least one possible transition.
    if (currRow.count(0) == len(currRow)):
        possibleDirs = MKWindDir.loc[
            (MKWindDir != 0).any(axis=1)
        ].index.to_list()

        nextDir = np.random.choice(possibleDirs)

    else:
        # Select the next direction using the transition probabilities.
        nextDirIndex = np.random.choice(
            len(currRow),
            p=currRow
        )

        nextDir = MKWindDir.keys()[nextDirIndex]

    return nextDir


def initializeWeatherClimate(zipCode, startDate, endDate):
    """
    Generates or loads climate data and its associated Markov chains.

    If a cached dataset exists for the same ZIP code and date range,
    it is reused to avoid unnecessary API requests.

    Otherwise, new weather Markov chains are generated and the
    resulting climate data is cached locally.
    """

    global climateData

    # Check whether cached climate data already exists.
    if os.path.isfile("markov_chains/cached_climate_data.csv"):

        with open(
            "markov_chains/cached_climate_data.csv",
            "r",
            encoding="utf-8"
        ) as file:

            # The first line stores the ZIP code and requested dates.
            first_line = file.readline().rstrip("\n")
            data_attributes = first_line.split(":")

            # Reuse cached data only if all parameters match.
            if (
                data_attributes[0] == zipCode
                and data_attributes[1] == startDate
                and data_attributes[2] == endDate
            ):

                climateData = pd.read_csv(
                    "markov_chains/cached_climate_data.csv",
                    skiprows=1
                )

                return 0

    # Generate new Markov chains using the requested climate period.
    weatherGen.genMKChain_Weather(zipCode, startDate, endDate)
    weatherGen.genMKChain_Wind(zipCode, startDate, endDate)
    weatherGen.genMKChain_Temp(zipCode, startDate, endDate)
    weatherGen.genMKChain_WindDir(zipCode, startDate, endDate)

    # Retrieve the underlying climate observations.
    climateData = weatherGen.getWeatherData(
        zipCode,
        startDate,
        endDate
    )

    # Save the parameters associated with the cached climate data.
    cached_data_attributes = f"{zipCode}:{startDate}:{endDate}"

    with open(
        "markov_chains/cached_climate_data.csv",
        'w',
        newline='',
        encoding='utf-8'
    ) as f:

        f.write(cached_data_attributes + '\n')
        climateData.to_csv(f)

    return 0


# ---------------------------------------------------------
# BLACKOUT FUNCTION
# ---------------------------------------------------------

def blackout(PG, importance):
    """
    Randomly takes nodes offline based on their importance category.

    Nodes are selected from the categories supplied in importance.
    The selected node is marked as offline in the power graph.
    """

    rankedList = []

    for i in importance:

        # Find online nodes belonging to the current category.
        nodeList = [
            n for n, attr in PG.nodes(data=True)
            if attr.get("type") == i
            and attr.get("status") == "online"
        ]

        if nodeList:

            # Randomize the order of nodes in this category.
            rankedList.extend(
                random.sample(nodeList, len(nodeList))
            )

            # Take the first selected node offline.
            PG.nodes[rankedList[0]]['status'] = "offline"


# ---------------------------------------------------------
# AIR AND HEAT POLLUTION MODEL PARAMETERS
# ---------------------------------------------------------

from math import ceil, cos, exp, expm1, floor, pi, sin, sqrt

# Each tuple contains:
# (capacity factor, CO2 emission rate, efficiency, heat fraction).
#
# Emission rates are measured in tonnes of CO2 per MWh.
# Efficiency and heat fraction are used when estimating waste heat.
# None indicates that the corresponding value is unknown or not applicable.
#
# Landfill gas uses biomass as a proxy.
PLANT_ATTRIBUTES = {
    "coal":                 (0.488, 1.050, 0.33, 0.40),
    "natural_gas_combined": (0.587, 0.437, 0.50, 0.40),
    "natural_gas_turbine":  (0.136, 0.437, 0.35, 0.60),
    "oil":                  (0.105, 1.109, 0.33, 0.40),
    "nuclear":              (0.911, 0.000, 0.33, 0.30),
    "hydroelectric":        (0.344, 0.000, 1.00, 0.00),
    "wind":                 (0.338, 0.000, 1.00, 0.00),
    "solar":                (0.240, 0.000, 1.00, 0.00),
    "biomass":              (0.584, None,  0.30, 0.40),
    "geothermal":           (0.659, None,  0.12, 0.20),
    "landfill_gas":         (0.584, None,  0.30, 0.40),
    "thermal":              (0.587, 0.437, 0.50, 0.40),
    "datacenter":           (None,  0.000, None, 0.80),
    "tsub":                 (None,  0.000, 1.00, 0.00),
    "dsub":                 (None,  0.000, 1.00, 0.00),
    "urban":                (None,  0.000, 1.00, 0.00),
    "suburban":             (None,  0.000, 1.00, 0.00),
}

# Width of each EnviroGrid cell in miles.
CELL_SIZE_MILES = 0.3

# Parameters controlling the movement and retention of CO2.
AIR_PARAMETERS = {
    "diffusivity": 1.50,       # km^2/h: rate of atmospheric spreading
    "plumeSigma": 1.00,        # km: initial plume spread
    "dailyRetention": 1.0,     # Fraction remaining after one day
}

# Parameters controlling the movement and cooling of excess heat.
HEAT_PARAMETERS = {
    "diffusivity": 0.025,          # km^2/h: rate of heat spreading
    "advectionFraction": 0.10,     # Fraction of wind velocity affecting heat
    "mixingHeight": 100.0,         # m: modeled atmospheric layer height
    "airHeatCapacity": 1200.0,     # J/(m^3*K): volumetric heat capacity
    "referenceTemperature": 20.0,  # C: reference temperature
    "calmCoolingTime": 1.0,        # h: cooling timescale without wind
    "windExchangeFactor": 0.25,    # Wind-dependent cooling coefficient
    "ventilationLength": 1.0,      # km: characteristic ventilation distance
    "substeps": 12,                # Minimum numerical steps per hour
}


# ---------------------------------------------------------
# POLLUTION CALCULATION FUNCTIONS
# ---------------------------------------------------------

def pollution_coefficients(PG, node):
    """
    Retrieves the environmental coefficients associated with a node.

    Thermal nodes can use a more specific fuel classification.
    If no matching classification exists, default coefficients
    are returned.
    """

    data = PG.nodes[node]
    kind = data["type"]

    # If a thermal node has a fuel attribute, use that fuel
    # to determine its emission and heat characteristics.
    if (
        kind == "thermal"
        and pd.notna(data.get("fuel"))
        and data.get("fuel")
    ):
        kind = str(data["fuel"]).strip().lower()

    return PLANT_ATTRIBUTES.get(
        kind,
        (None, None, 1.0, 0.0)
    )


def pollution_cell(node):
    """
    Converts a power network node ID into a NumPy grid position.

    Network node IDs use (column, row).
    NumPy arrays use [row, column].

    The conversion is necessary so pollution is placed in the
    correct EnviroGrid cell.
    """

    if isinstance(node, str):

        col, row = node.strip().strip("()").split(",")

        return int(row), int(col)

    return int(node[1]), int(node[0])


def calculateCO2(PG, node, powerW, hours):
    """
    Calculates CO2 emissions from a power-generating node.

    Inputs:
        PG: Power network
        node: Node ID
        powerW: Electrical output in watts
        hours: Operating time in hours

    Output:
        CO2 emissions in metric tonnes.

    The calculation converts watts to megawatts and multiplies
    by operating hours and the node's emission factor.
    """

    # Retrieve the node's CO2 emission factor.
    _, rate, _, _ = pollution_coefficients(PG, node)

    # Skip nodes without a known emission factor.
    if rate is None:
        return None

    # Convert watts to megawatts and calculate total emissions.
    return max(0.0, powerW) / 1e6 * hours * rate


def calculateGeneratorTestCO2(PG, node_id, day,
                               test_probability=1/30,
                               generator_hp=1000,
                               load_fraction=0.50,
                               test_hours=1):
    """
    Simulates direct CO2 emissions from diesel backup-generator testing.

    Each data center has an independent probability of being tested
    on a given simulated day.

    Assumptions:
        - Backup generators use diesel.
        - Generator rating is 1,000 horsepower.
        - Generator operates at 50% load.
        - Each test lasts one hour.
        - Daily testing probability is 1/30.
        - The test occurs during one randomly selected hour.

    Output:
        A dictionary containing the node, day, hour, and CO2 emissions.
        Returns None if the node is not a data center or no test occurs.

    Emissions are returned in metric tonnes of CO2.
    """

    data = PG.nodes[node_id]

    # Only data center nodes can have backup-generator testing.
    if data.get("type") != "datacenter":
        return None

    # Randomly determine whether a test occurs today.
    if random.random() >= test_probability:
        return None

    # EPA AP-42 Section 3.4, Table 3.4-1:
    # Diesel CO2 emission factor in pounds per horsepower-hour.
    co2_factor = 1.16

    # Calculate total CO2 emitted during the generator test.
    co2_lb = (
        generator_hp
        * load_fraction
        * test_hours
        * co2_factor
    )

    # Convert pounds of CO2 into metric tonnes.
    co2_tonnes = co2_lb / 2204.6226

    # Randomly choose the hour when the generator test occurs.
    test_hour = random.randrange(24)

    return {
        "node": node_id,
        "day": day,
        "hour": test_hour,
        "co2_emissions_tonnes": co2_tonnes
    }


def calculateWasteHeat(PG, node, supplyW, demandW, hours):
    """
    Estimates sensible waste heat generated by a node.

    For power plants:
        Waste heat is estimated from electrical output,
        conversion efficiency, and the sensible heat fraction.

    For data centers:
        Waste heat is estimated from electrical demand
        and the data center's heat fraction.

    Output:
        Waste heat in MWh thermal.
    """

    _, _, efficiency, fraction = pollution_coefficients(PG, node)

    # Data centers convert most of their consumed electricity
    # into heat, so heat is based on electrical demand.
    if PG.nodes[node]["type"] == "datacenter":
        return max(0.0, demandW) / 1e6 * hours * fraction

    # For generators, calculate the energy lost during conversion
    # and multiply by the fraction represented as sensible heat.
    return (
        max(0.0, supplyW)
        / 1e6
        * hours
        * (1/efficiency - 1)
        * fraction
    )


# ---------------------------------------------------------
# WIND MOVEMENT AND POLLUTION DISPERSION
# ---------------------------------------------------------

# Maps compass directions to angles.
# North is 0 degrees, east is 90 degrees, and so on.
COMPASS = {
    d: i * pi / 8
    for i, d in enumerate(
        (
            "N", "NNE", "NE", "ENE",
            "E", "ESE", "SE", "SSE",
            "S", "SSW", "SW", "WSW",
            "W", "WNW", "NW", "NNW"
        )
    )
}


def wind_displacement_cells(direction, speed, cell_km):
    """
    Calculates how far wind moves pollution during one hour.

    Inputs:
        direction: Meteorological wind direction
        speed: Wind speed in km/h
        cell_km: Width of one grid cell in kilometers

    Output:
        (row displacement, column displacement), measured in cells.

    Meteorological directions indicate where wind comes FROM.
    For example, a north wind moves pollution toward the south.
    """

    angle = COMPASS[direction]

    # Convert wind speed into grid-cell displacement.
    distance = speed / cell_km

    # Rows increase southward and columns increase eastward.
    return distance * cos(angle), -distance * sin(angle)


def rasterize_puffs(puffs, shape):
    """
    Converts the Gaussian pollution puffs into a 2D grid.

    Each puff stores:
        row: Center row
        col: Center column
        a: Row variance
        b: Covariance
        d: Column variance
        mass: Total CO2 mass

    The Gaussian distribution determines how much pollution
    is assigned to each surrounding grid cell.

    Output:
        A 2D NumPy array containing CO2 tonnes per cell.
    """

    rows, cols = shape
    out = np.zeros(shape)

    # Process each individual pollution puff.
    for row, col, a, b, d, mass in puffs:

        # Limit calculations to the region containing most
        # of the Gaussian distribution.
        radius = 4 * sqrt(max(a + abs(b), d + abs(b)))

        i0 = max(0, floor(row-radius))
        i1 = min(rows, ceil(row+radius))

        j0 = max(0, floor(col-radius))
        j1 = min(cols, ceil(col+radius))

        # Skip puffs that do not overlap the grid.
        if i1 <= i0 or j1 <= j0:
            continue

        # Calculate the distance from each cell to the puff center.
        dy = np.arange(i0, i1)[:, None] - row
        dx = np.arange(j0, j1)[None, :] - col

        # Determinant of the covariance matrix.
        det = a*d-b*b

        # Evaluate the bivariate Gaussian distribution.
        exponent = (
            -0.5
            * (d*dy**2 - 2*b*dy*dx + a*dx**2)
            / det
        )

        # Add the puff's contribution to the grid.
        out[i0:i1, j0:j1] += (
            mass / (2*pi*sqrt(det))
            * np.exp(exponent)
        )

    return out


# ---------------------------------------------------------
# AIR POLLUTION SIMULATION
# ---------------------------------------------------------

def runAirPollutionSim(PG, powerHistory, grid, windSpeedHistory,
                       windDirHistory, side_miles=None,
                       generatorTestingHistory=None):
    """
    Simulates the movement and dispersion of CO2 across EnviroGrid.

    Sources of CO2:
        1. Existing power-generating nodes.
        2. Direct emissions from data center backup-generator testing.

    The model represents pollution as Gaussian puffs that move
    with wind and spread through atmospheric diffusion.

    Inputs:
        PG: Power network
        powerHistory: Daily power DataFrames
        grid: Initial EnviroGrid
        windSpeedHistory: Daily wind speeds
        windDirHistory: Hourly wind directions
        side_miles: Grid cell width in miles
        generatorTestingHistory: Recorded generator tests

    Output:
        history[day][row][col], containing daily average CO2
        tonnes per grid cell.
    """

    shape = np.shape(grid)

    # Convert the cell width from miles to kilometers.
    cell_km = (
        CELL_SIZE_MILES if side_miles is None else side_miles
    ) * 1.609344

    # Calculate the diffusion coefficient in grid-cell units.
    diffusion = 2 * AIR_PARAMETERS["diffusivity"] / cell_km**2

    # Convert the initial plume spread into grid-cell units.
    sigma = AIR_PARAMETERS["plumeSigma"] / cell_km

    # Convert daily retention into an hourly retention factor.
    survival = AIR_PARAMETERS["dailyRetention"]**(1/24)

    # Each puff stores its location, covariance, and remaining mass.
    puffs = np.empty((0, 6))

    # Stores the final daily pollution maps.
    history = []

    # Process each simulation day.
    for day, powerInfo in enumerate(powerHistory):

        # Create an empty pollution source grid for the day.
        source = np.zeros(shape)

        # Calculate CO2 emissions from existing power generators.
        for node, info in powerInfo.iterrows():

            emissions = calculateCO2(
                PG,
                node,
                info["supply"],
                1
            )

            # Add emissions to the cell containing the generating node.
            if emissions is not None and emissions > 0:
                source[pollution_cell(node)] += emissions

        # Stores the accumulated daily average pollution.
        daily = np.zeros(shape)

        # Process each of the 24 hourly wind directions.
        for hour, direction in enumerate(windDirHistory[day]):

            # Calculate wind movement in grid-cell units.
            dr, dc = wind_displacement_cells(
                direction,
                windSpeedHistory[day],
                cell_km
            )

            # Move existing puffs with the wind.
            puffs[:, :2] += (dr, dc)

            # Increase puff variance to represent atmospheric diffusion.
            puffs[:, [2, 4]] += diffusion

            # Apply the hourly pollution retention factor.
            puffs[:, 5] *= survival

            # Begin with the regular power-plant emissions.
            hourly_source = source.copy()

            # Add direct data center generator emissions.
            # These are only added during the hour in which testing occurs.
            if generatorTestingHistory is not None:

                for test in generatorTestingHistory[day]:

                    if test["hour"] == hour:

                        node = test["node"]

                        hourly_source[pollution_cell(node)] += (
                            test["co2_emissions_tonnes"]
                        )

            # Find grid cells containing a positive pollution source.
            rr, cc = np.nonzero(hourly_source > 0)

            # Retrieve the pollution mass at those cells.
            mass = hourly_source[rr, cc]

            # Calculate the initial puff variance.
            variance = sigma**2 + diffusion / 2

            # Create new Gaussian puffs for this hour's emissions.
            releases = np.column_stack((
                rr + dr / 2,
                cc + dc / 2,
                np.full(len(rr), variance + dr**2 / 12),
                np.full(len(rr), dr * dc / 12),
                np.full(len(rr), variance + dc**2 / 12),
                mass
            ))

            # Add the newly released puffs to existing puffs.
            puffs = np.concatenate(
                (puffs, releases),
                axis=0
            )

            # Convert all current puffs into a grid and accumulate
            # one twenty-fourth of the hourly concentration map.
            daily += rasterize_puffs(puffs, shape) / 24

        # Store the completed daily pollution map.
        history.append(daily.tolist())

    return history


# ---------------------------------------------------------
# HEAT POLLUTION MOVEMENT
# ---------------------------------------------------------

def _shift_zero(grid, dr, dc):
    """
    Moves a 2D grid by fractional row and column distances.

    Bilinear interpolation distributes values between neighboring
    cells when the displacement is not a whole number.

    Values shifted beyond the grid boundaries are discarded.
    """

    rows, cols = grid.shape
    out = np.zeros_like(grid)

    # Separate displacement into integer and fractional components.
    ir, ic = floor(dr), floor(dc)
    fr, fc = dr-ir, dc-ic

    # Each cell can contribute to two neighboring rows.
    for rshift, rw in ((ir, 1-fr), (ir+1, fr)):

        if rw == 0:
            continue

        # Determine the valid source row range.
        rs, re = max(0, -rshift), min(rows, rows-rshift)

        if re <= rs:
            continue

        # Each cell can also contribute to two neighboring columns.
        for cshift, cw in ((ic, 1-fc), (ic+1, fc)):

            if cw == 0:
                continue

            # Determine the valid source column range.
            cs, ce = max(0, -cshift), min(cols, cols-cshift)

            if ce > cs:

                # Move the values while distributing them
                # according to the fractional displacement.
                out[
                    rs+rshift:re+rshift,
                    cs+cshift:ce+cshift
                ] += (
                    rw*cw*grid[rs:re, cs:ce]
                )

    return out


# ---------------------------------------------------------
# HEAT POLLUTION SIMULATION
# ---------------------------------------------------------

def runHeatPollutionSim(PG, powerHistory, grid, windSpeedHistory,
                        windDirHistory, tempHistory, side_miles=None):
    """
    Simulates excess air temperature caused by power infrastructure.

    Heat sources include:
        - Waste heat from generating plants.
        - Heat produced by data center electricity consumption.

    Heat moves through the grid due to wind advection and diffusion.
    It is also reduced by cooling and atmospheric exchange.

    Output:
        history[day][row][col], containing daily average excess
        air temperature in degrees Celsius.
    """

    shape = np.shape(grid)

    # Convert grid-cell width from miles to meters and kilometers.
    cell_m = (
        CELL_SIZE_MILES if side_miles is None else side_miles
    ) * 1609.344

    cell_km = cell_m/1000

    p = HEAT_PARAMETERS

    # Stores the current excess temperature across the grid.
    theta = np.zeros(shape)

    history = []

    # Process each simulation day.
    for day, powerInfo in enumerate(powerHistory):

        # Create an empty grid for the day's heat sources.
        source = np.zeros(shape)

        speed = windSpeedHistory[day]

        # Calculate waste heat from every power network node.
        for node, info in powerInfo.iterrows():

            heat = calculateWasteHeat(
                PG,
                node,
                info["supply"],
                info["demand"],
                1
            )

            # Add the heat to the node's corresponding grid cell.
            if heat > 0:
                source[pollution_cell(node)] += heat

        # Calculate the effective volumetric heat capacity
        # of the modeled air layer at the current temperature.
        rho_cp = (
            p["airHeatCapacity"]
            * (p["referenceTemperature"] + 273.15)
            / (tempHistory[day] + 273.15)
        )

        # Convert the heat energy into a temperature increase.
        source = (
            source * 3.6e9
            / (rho_cp * cell_m**2 * p["mixingHeight"])
        )

        # Calculate the rate at which excess heat is removed.
        # Cooling increases with wind speed.
        cooling = (
            1/p["calmCoolingTime"]
            + p["windExchangeFactor"]
            * speed
            / p["ventilationLength"]
        )

        daily = np.zeros(shape)

        # Process each hourly wind direction.
        for direction in windDirHistory[day]:

            # Calculate wind displacement in grid-cell units.
            dr, dc = wind_displacement_cells(
                direction,
                speed,
                cell_km
            )

            # Heat is advected at a fraction of the wind speed.
            dr *= p["advectionFraction"]
            dc *= p["advectionFraction"]

            # Choose enough numerical substeps to maintain stability.
            # This limits diffusion and prevents excessively large
            # movement during an individual numerical step.
            n = max(
                int(p["substeps"]),
                ceil(p["diffusivity"]/(.24*cell_km**2)),
                ceil(abs(dr)),
                ceil(abs(dc))
            )

            # Duration of each numerical substep in hours.
            dt = 1/n

            # Diffusion coefficient for the current substep.
            alpha = p["diffusivity"]*dt/cell_km**2

            # Calculate the cooling factor for half a time step.
            loss = exp(-cooling*dt/2)

            # Calculate the heat-source contribution during half a step.
            gain = (
                -expm1(-cooling*dt/2)/cooling
                if cooling else dt/2
            )

            # Accumulates the average temperature over the hour.
            mean = np.zeros(shape)

            # Perform the smaller numerical time steps.
            for _ in range(n):

                # Preserve the temperature before this substep.
                old = theta

                # Apply half-step cooling and heating, then move
                # the temperature anomaly according to wind.
                moved = _shift_zero(
                    loss*theta + gain*source,
                    dr*dt,
                    dc*dt
                )

                # Apply the five-point finite-difference diffusion
                # approximation to spread heat into neighboring cells.
                diffused = (1-4*alpha)*moved

                diffused[1:, :] += alpha*moved[:-1, :]
                diffused[:-1, :] += alpha*moved[1:, :]
                diffused[:, 1:] += alpha*moved[:, :-1]
                diffused[:, :-1] += alpha*moved[:, 1:]

                # Apply the second half of the heating/cooling step.
                theta = loss*diffused + gain*source

                # Use the average of the old and new temperatures
                # to estimate the temperature over this substep.
                mean += (old+theta)*(dt/2)

            # Add the hourly average to the daily accumulation.
            daily += mean/24

        # Store the completed daily temperature map.
        history.append(daily.tolist())

    return history


# ---------------------------------------------------------
# AI TRAINING ENERGY DEMAND
# ---------------------------------------------------------

def aitraining_default(PG, node_id, day,
                       training_runs=(1, 5), training_hours=1):
    """
    Estimates electricity consumption from AI model training
    at a data center.

    Assumptions:
        - Every data center is modeled as medium-sized.
        - Each data center has 8,192 GPUs.
        - Each GPU uses 700 watts.
        - Average GPU utilization is 80%.
        - Power usage effectiveness (PUE) is 1.54.
        - Each training run lasts training_hours.
        - The number of training runs is randomly selected.

    Output:
        A dictionary containing the data center's training activity
        and estimated electricity consumption in MWh.
    """

    # Number of GPUs assumed at each data center.
    gpu_count = 8192

    # Power consumption of each GPU in kilowatts.
    gpu_power = 0.700

    # Fraction of GPU capacity being used during training.
    utilization = 0.80

    # PUE accounts for additional facility energy consumption
    # beyond the direct power used by computing equipment.
    pue = 1.54

    data = PG.nodes[node_id]

    # Only data center nodes can perform AI training.
    if data.get("type", data.get("Type")) != "datacenter":
        return None

    # Randomly select the number of training runs for the day.
    runs = random.randint(*training_runs)

    # Calculate total hours spent training.
    operating_hours = runs * training_hours

    # Calculate total energy consumption.
    # GPU count × GPU power × utilization × hours × PUE.
    # Dividing by 1000 converts kWh into MWh.
    energy_mwh = (
        gpu_count
        * gpu_power
        * utilization
        * operating_hours
        * pue
        / 1000
    )

    return {
        "node": node_id,
        "day": day,
        "gpu_count": gpu_count,
        "training_runs": runs,
        "energy_mwh": energy_mwh
    }


def dispatchAIDemand(PG, powerInfo, aiDemand):
    """
    Attempts to supply additional electricity demand from AI training.

    Additional demand is assigned to available thermal, coal,
    and gas generators.

    The function uses the available difference between generator
    supply and demand to determine how much additional power
    each generator can provide.

    Output:
        Updated powerInfo DataFrame and any remaining unsupplied
        AI demand.
    """

    # Amount of AI demand that still needs to be supplied.
    remaining = aiDemand

    # Identify online generators that can provide additional power.
    generators = [
        node for node in PG.nodes
        if PG.nodes[node].get("type") in ["thermal", "coal", "gas"]
        and PG.nodes[node].get("status") == "online"
    ]

    # Attempt to satisfy the AI demand using available generators.
    for node in generators:

        # Stop when all additional demand has been supplied.
        if remaining <= 0:
            break

        # Calculate the generator's available power.
        # Available power is its supply minus its existing demand.
        available = max(
            0,
            powerInfo.loc[node, "supply"]
            - powerInfo.loc[node, "demand"]
        )

        # Assign as much additional power as possible without
        # exceeding the available amount or remaining AI demand.
        additional = min(available, remaining)

        # Update the generator's power supply.
        powerInfo.loc[node, "supply"] -= 0
        powerInfo.loc[node, "supply"] += additional

        # Reduce the remaining unsupplied AI demand.
        remaining -= additional

    return powerInfo, remaining
