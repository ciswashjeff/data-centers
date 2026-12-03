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
    PG = nx.from_pandas_edgelist(powerEdges, source="source", target="target", edge_attr=None)

    print(powerNodes)

    # CHANGED: node attributes are now assigned BY NODE ID. Before, they were assigned by position:
    #     nodes = [n for n in PG.nodes]; dict(zip(nodes, list(powerNodes[col])))
    # PG.nodes is ordered by first appearance in the EDGE list, but powerNodes is in NODELIST order,
    # so the two orders differ and every node received another node's type/status/voltage
    # (e.g. urban nodes sitting on suburban cells, and calculateNodePower using the wrong type).
    # It also silently dropped nodes that appear in no edge.
    # add_nodes_from keeps nodes without any edge; node ids stay the strings read from the CSV,
    # e.g. "(col, row)".
    PG.add_nodes_from(powerNodes.index)
    for col in powerNodes:
        nx.set_node_attributes(PG, powerNodes[col].to_dict(), col)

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
            if nodeType in ["solar", "wind", "hydroelectric", "nuclear", "thermal", "coal", "gas"]:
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

'''
# Air and heat pollution
# Existing NetworkX, power and weather functions are unchanged.
'''
from math import ceil, cos, exp, expm1, floor, pi, sin, sqrt


# Capacity factors are reference values only: supply is already calculated.
# None = unknown/not applicable. Landfill gas uses biomass as a proxy.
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
    "geothermal":          (0.659, None,  0.12, 0.20),
    "landfill_gas":        (0.584, None,  0.30, 0.40),
    "thermal":             (0.587, 0.437, 0.50, 0.40),
    "datacenter":          (None,  0.000, None, 0.80),
    "tsub":                (None,  0.000, 1.00, 0.00),
    "dsub":                (None,  0.000, 1.00, 0.00),
    "urban":               (None,  0.000, 1.00, 0.00),
    "suburban":            (None,  0.000, 1.00, 0.00),
}

# Environmental coefficients used by the differential equations.
CELL_SIZE_MILES = 0.3
AIR_PARAMETERS = {
    "diffusivity": 1.50,       # km^2/h
    "plumeSigma": 1.00,        # km
    "dailyRetention": 1.0,    # fraction per day
}
HEAT_PARAMETERS = {
    "diffusivity": 0.025,      # km^2/h
    "advectionFraction": 0.10, # fraction of wind velocity
    "mixingHeight": 100.0,    # m
    "airHeatCapacity": 1200.0,# J/(m^3*K), reference value
    "referenceTemperature": 20.0, # C
    "calmCoolingTime": 1.0,    # h
    "windExchangeFactor": 0.25,
    "ventilationLength": 1.0, # km
    "substeps": 12,           # minimum steps/h
}

# Read a node's pollution coefficients without changing the graph.
# Output: (capacity factor, CO2 rate, efficiency, sensible heat fraction).
def pollution_coefficients(PG, node):
    data = PG.nodes[node]
    kind = data["type"]
    if kind == "thermal" and pd.notna(data.get("fuel")) and data.get("fuel"):
        kind = str(data["fuel"]).strip().lower()
    return PLANT_ATTRIBUTES.get(kind, (None, None, 1.0, 0.0))

# Input: node ID such as "(10, 15)" or (10, 15), written as (col, row).
# Output: (row, col), both integers, i.e. the order numpy arrays are indexed in;
# does not modify the graph.
# CHANGED: node IDs are (col, row) everywhere now (see powerNetGenerator.py). This function used
# to read the ID as (row, col), so a node with col >= 125 raised "IndexError: index 125 is out of
# bounds for axis 0 with size 125" and the others were placed on the transposed cell.
def pollution_cell(node):
    if isinstance(node, str):
        col, row = node.strip().strip("()").split(",")
        return int(row), int(col)
    return int(node[1]), int(node[0])

# Inputs: graph, node, electrical supply (W), time (h).
# Output: CO2 tonnes, or None if the rate is unknown.
# M = P(MW) * hours * emission rate (tonnes/MWh).
def calculateCO2(PG, node, powerW, hours):
    _, rate, _, _ = pollution_coefficients(PG, node)
    if rate is None:
        return None
    return max(0.0, powerW) / 1e6 * hours * rate


def calculateGeneratorTestCO2(PG, node_id, day,
                              test_probability=1/30,
                              generator_hp=1000,
                              load_fraction=0.50,
                              test_hours=1):
    """
    Randomly simulate scheduled diesel backup-generator testing
    at a data center.

    Returns direct CO2 emissions in metric tonnes.
    """

    data = PG.nodes[node_id]

    if data.get("type") != "datacenter":
        return None

    # Randomly determine whether testing occurs today
    if random.random() >= test_probability:
        return None

    # EPA AP-42 Section 3.4, Table 3.4-1
    co2_factor = 1.16  # lb CO2 per horsepower-hour

    co2_lb = (
        generator_hp
        * load_fraction
        * test_hours
        * co2_factor
    )

    co2_tonnes = co2_lb / 2204.6226

    # Randomly select the hour when testing occurs
    test_hour = random.randrange(24)

    return {
        "node": node_id,
        "day": day,
        "hour": test_hour,
        "co2_emissions_tonnes": co2_tonnes
    }
# Inputs: graph, node, supply/demand (W), time (h).
# Output: sensible waste heat (MWh thermal).
# Plant: Q = P(MW)*hours*(1/efficiency - 1)*fraction.
# Data center: Q = demand(MW)*hours*fraction.
def calculateWasteHeat(PG, node, supplyW, demandW, hours):
    _, _, efficiency, fraction = pollution_coefficients(PG, node)
    if PG.nodes[node]["type"] == "datacenter":
        return max(0.0, demandW) / 1e6 * hours * fraction
    return max(0.0, supplyW) / 1e6 * hours * (1/efficiency - 1) * fraction

# Meteorological wind direction (from), speed (km/h), cell width (km).
# Output: row and column displacement in one hour (cells).
COMPASS = {d: i * pi / 8 for i, d in enumerate(
    ("N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"))}
def wind_displacement_cells(direction, speed, cell_km):
    # Meteorological direction is where wind comes FROM. Rows increase south.
    angle = COMPASS[direction]
    distance = speed / cell_km
    return distance * cos(angle), -distance * sin(angle)

# Input: puff array, grid shape. Output: 2D CO2 tonnes/cell.
def rasterize_puffs(puffs, shape):
    rows, cols = shape
    out = np.zeros(shape)
    for row, col, a, b, d, mass in puffs:
        radius = 4 * sqrt(max(a + abs(b), d + abs(b)))
        i0, i1 = max(0, floor(row-radius)), min(rows, ceil(row+radius))
        j0, j1 = max(0, floor(col-radius)), min(cols, ceil(col+radius))
        if i1 <= i0 or j1 <= j0:
            continue
        dy = np.arange(i0, i1)[:, None] - row
        dx = np.arange(j0, j1)[None, :] - col
        det = a*d-b*b
        exponent = -0.5*(d*dy**2-2*b*dy*dx+a*dx**2)/det
        out[i0:i1, j0:j1] += mass/(2*pi*sqrt(det))*np.exp(exponent)
    return out

# AIR POLLUTION
# dC/dt = -u dot grad(C) + K laplacian(C) + S_CO2.
# Inputs: PG (read only), powerHistory (daily DataFrames in W), 2D grid,
# daily wind speeds (km/h), 24 hourly wind directions per day, cell width (mi).
# Output: history[day][row][col], daily mean CO2 tonnes per cell.
# Unknown emission factors are omitted; this is not a complete emissions inventory.

def runAirPollutionSim(PG, powerHistory, grid, windSpeedHistory,
                       windDirHistory, side_miles=None,
                       generatorTestingHistory=None):

    shape = np.shape(grid)
    cell_km = (CELL_SIZE_MILES if side_miles is None else side_miles) * 1.609344
    diffusion = 2 * AIR_PARAMETERS["diffusivity"] / cell_km**2
    sigma = AIR_PARAMETERS["plumeSigma"] / cell_km
    survival = AIR_PARAMETERS["dailyRetention"]**(1/24)

    # Each puff stores row, col, row variance, covariance, col variance, mass.
    puffs = np.empty((0, 6))
    history = []

    # Process each simulation day
    for day, powerInfo in enumerate(powerHistory):

        source = np.zeros(shape)

        # Calculate existing power-plant emissions
        for node, info in powerInfo.iterrows():
            emissions = calculateCO2(PG, node, info["supply"], 1)

            if emissions is not None and emissions > 0:
                source[pollution_cell(node)] += emissions

        daily = np.zeros(shape)

        # Process each hourly wind direction
        for hour, direction in enumerate(windDirHistory[day]):

            dr, dc = wind_displacement_cells(
                direction, windSpeedHistory[day], cell_km
            )

            puffs[:, :2] += (dr, dc)
            puffs[:, [2, 4]] += diffusion
            puffs[:, 5] *= survival

            # Start with existing power-plant emissions
            hourly_source = source.copy()

            # Add backup-generator emissions during the testing hour
            if generatorTestingHistory is not None:
                for test in generatorTestingHistory[day]:
                    if test["hour"] == hour:
                        node = test["node"]

                        hourly_source[pollution_cell(node)] += (
                            test["co2_emissions_tonnes"]
                        )

            # Get the sources for this particular hour
            rr, cc = np.nonzero(hourly_source > 0)
            mass = hourly_source[rr, cc]

            variance = sigma**2 + diffusion / 2

            releases = np.column_stack((
                rr + dr / 2,
                cc + dc / 2,
                np.full(len(rr), variance + dr**2 / 12),
                np.full(len(rr), dr * dc / 12),
                np.full(len(rr), variance + dc**2 / 12),
                mass
            ))

            puffs = np.concatenate((puffs, releases), axis=0)

            daily += rasterize_puffs(puffs, shape) / 24

        history.append(daily.tolist())

    return history

# Bilinear advection, zero anomaly outside the rectangular grid.
def _shift_zero(grid, dr, dc):
    rows, cols = grid.shape
    out = np.zeros_like(grid)
    ir, ic = floor(dr), floor(dc)
    fr, fc = dr-ir, dc-ic
    for rshift, rw in ((ir, 1-fr), (ir+1, fr)):
        if rw == 0:
            continue
        rs, re = max(0, -rshift), min(rows, rows-rshift)
        if re <= rs:
            continue
        for cshift, cw in ((ic, 1-fc), (ic+1, fc)):
            if cw == 0:
                continue
            cs, ce = max(0, -cshift), min(cols, cols-cshift)
            if ce > cs:
                out[rs+rshift:re+rshift, cs+cshift:ce+cshift] += (
                    rw*cw*grid[rs:re, cs:ce]
                )
    return out

# HEAT POLLUTION
# dtheta/dt = -u_eff dot grad(theta) + K laplacian(theta) + q - lambda*theta.
# Inputs: same as air pollution, plus daily ambient temperature (C).
# Output: history[day][row][col], daily mean excess air temperature (C).
# Coefficients are illustrative, not calibrated. Power is constant per day.
def runHeatPollutionSim(PG, powerHistory, grid, windSpeedHistory,
                        windDirHistory, tempHistory, side_miles=None):
    shape = np.shape(grid)
    cell_m = (CELL_SIZE_MILES if side_miles is None else side_miles) * 1609.344
    cell_km = cell_m/1000
    p = HEAT_PARAMETERS
    theta = np.zeros(shape)
    history = []

    for day, powerInfo in enumerate(powerHistory):
        source = np.zeros(shape)
        speed = windSpeedHistory[day]
        for node, info in powerInfo.iterrows():
            heat = calculateWasteHeat(PG, node, info["supply"], info["demand"], 1)
            if heat > 0:
                source[pollution_cell(node)] += heat

        # Convert hourly MWh heat to K/h using the modeled air-layer heat capacity.
        rho_cp = p["airHeatCapacity"] * (p["referenceTemperature"] + 273.15) / (tempHistory[day] + 273.15)
        source = source*3.6e9 / (rho_cp*cell_m**2*p["mixingHeight"])
        cooling = 1/p["calmCoolingTime"] + p["windExchangeFactor"]*speed/p["ventilationLength"]
        daily = np.zeros(shape)

        for direction in windDirHistory[day]:
            dr, dc = wind_displacement_cells(direction, speed, cell_km)
            dr *= p["advectionFraction"]
            dc *= p["advectionFraction"]
            # Stable substeps: diffusion alpha <= .24 and <= one cell of advection.
            n = max(int(p["substeps"]), ceil(p["diffusivity"]/(.24*cell_km**2)),
                    ceil(abs(dr)), ceil(abs(dc)))
            dt = 1/n
            alpha = p["diffusivity"]*dt/cell_km**2
            loss = exp(-cooling*dt/2)
            gain = -expm1(-cooling*dt/2)/cooling if cooling else dt/2
            mean = np.zeros(shape)

            for _ in range(n):
                old = theta
                # Half-step heating/cooling, bilinear advection, five-point diffusion.
                moved = _shift_zero(loss*theta + gain*source, dr*dt, dc*dt)
                diffused = (1-4*alpha)*moved
                diffused[1:, :] += alpha*moved[:-1, :]
                diffused[:-1, :] += alpha*moved[1:, :]
                diffused[:, 1:] += alpha*moved[:, :-1]
                diffused[:, :-1] += alpha*moved[:, 1:]
                # Second half-step heating/cooling; trapezoidal time average.
                theta = loss*diffused + gain*source
                mean += (old+theta)*(dt/2)
            daily += mean/24
        history.append(daily.tolist())
    return history

def aitraining_default(PG, node_id, day, training_runs=(1, 5), training_hours=1):
    """Ignores size; every data center is medium (8,192 GPUs)."""

    gpu_count = 8192
    gpu_power = 0.700
    utilization = 0.80
    pue = 1.54

    data = PG.nodes[node_id]

    if data.get("type", data.get("Type")) != "datacenter":
        return None

    runs = random.randint(*training_runs)
    operating_hours = runs * training_hours

    energy_mwh = (
        gpu_count * gpu_power * utilization
        * operating_hours * pue / 1000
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
    Supply additional AI training demand using available
    thermal, coal, and gas generators.
    """

    remaining = aiDemand

    generators = [
        node for node in PG.nodes
        if PG.nodes[node].get("type") in ["thermal", "coal", "gas"]
        and PG.nodes[node].get("status") == "online"
    ]

    for node in generators:
        if remaining <= 0:
            break

        available = max(
            0,
            powerInfo.loc[node, "supply"] - powerInfo.loc[node, "demand"]
        )

        additional = min(available, remaining)

        powerInfo.loc[node, "supply"] -= 0
        powerInfo.loc[node, "supply"] += additional

        remaining -= additional

    return powerInfo, remaining
