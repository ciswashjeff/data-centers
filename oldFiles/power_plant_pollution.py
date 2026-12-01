'''
Power plant Pollution estimations.

Capacity Factors come from the previous work on power plant research, the direct CO2 emissions for coal, natural gas, and oil are in 2023 U.S. fuel average eia values (metric tonnes/MWh).

For plant-level NOx and SO2, obtain measured output emission rates (lb/MWh) from EPA eGRID and pass them to estimate plant pollution.
'''

PLANT_TYPES = {
    #plant type: capacity factor, direct fossil CO2 tonnes/MWh
    "coal": { "capacity_factor": 0.488, "co2_rate": 1.050 },
    "natural_gas_combined": { "capacity_factor": 0.587, "co2_rate": 0.437 },
    "natural_gas_turbine": { "capacity_factor": 0.136, "co2_rate": 0.437 },
    "oil": { "capacity_factor": 0.105, "co2_rate": 1.109 },
    "nuclear": { "capacity_factor": 0.911, "co2_rate": 0.0 },
    "hydro": { "capacity_factor": 0.344, "co2_rate": 0.0 },
    "wind": { "capacity_factor": 0.338, "co2_rate": 0.0 },
    "solar": { "capacity_factor": 0.240, "co2_rate": 0.0 },
    "biomass": { "capacity_factor": 0.584, "co2_rate": None },
    "geothermal": { "capacity_factor": 0.659, "co2_rate": None},
}

# Notes on zero vs None
'''
Zeros for noncombustion plants mean zero direct operational CO2,
not zero life-cycle emissions or environmental impacts.

Some geothermal facilities emit CO2, and biomass combustion
releases biogenic CO2.

Natural gas combined-cycle and simple-turbine plants currently
use the same fuel-average CO2 rate. Actual emissions may differ
because of differences in plant efficiency.
'''


def estimate_pollution(plant_type, capacity_mw, hours = 24, capacity_factor = None, co2_rate = None, nox_rate = None, so2_rate = None):
    '''
    Estimate pollution from a power plant.

    Parameters:
        plant_type (str): Type of the power plant (e.g., 'coal', 'natural_gas_combined').
        capacity_mw (float): Capacity of the plant in megawatts.
        hours (int): Number of hours to estimate pollution for (default is 24).
        capacity_factor (float): Optional override for the plant's capacity factor.
        co2_rate (float): Optional override for the plant's CO2 emission rate in tonnes/MWh.
        nox_rate (float): Optional override for the plant's NOx emission rate in lb/MWh.
    Returns:
        dict: Estimated pollution metrics including CO2 emissions, NOx, and SO2.
    '''
    if plant_type not in PLANT_TYPES:
        raise ValueError(f"Unknown plant type: {plant_type}")

    # Use provided capacity factor and CO2 rate or default to the values from PLANT_TYPES
    if capacity_factor is None:
        capacity_factor = PLANT_TYPES[plant_type]["capacity_factor"]
    if co2_rate is None:
        co2_rate = PLANT_TYPES[plant_type]["co2_rate"]

    # Calculate energy produced in MWh
    energy_mwh = capacity_mw * hours * capacity_factor

    # Calculate CO2 emissions
    co2_emissions = energy_mwh * co2_rate if co2_rate is not None else None

    # Placeholder for NOx and SO2 emissions; these would be obtained from EPA eGRID data
    nox_emissions = None  # Replace with actual calculation or data retrieval
    so2_emissions = None  # Replace with actual calculation or data retrieval

    return {
        "energy_mwh": energy_mwh,
        "co2_emissions_tonnes": co2_emissions,
        "nox_emissions_lb": nox_emissions,
        "so2_emissions_lb": so2_emissions,
    }
   
