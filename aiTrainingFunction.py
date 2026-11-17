import networkx as nx
import random


# --------------------------------------------------
# 1. Find the datacenter and its connected power grid
# --------------------------------------------------

def get_connected_generators(PG):
    # Identify all datacenter nodes in the power grid.
    datacenter_nodes = [
        node for node, data in PG.nodes(data=True)
        if data.get("Type") == "datacenter"
    ]

    # Check that the graph contains a datacenter.
    if not datacenter_nodes:
        raise ValueError("No datacenter node found.")

    # Use the first datacenter found in the graph.
    datacenter = datacenter_nodes[0]

    # Find all nodes in the same connected component.
    connected_nodes = nx.node_connected_component(PG, datacenter)

    # Return the connected nodes.
    return connected_nodes


# --------------------------------------------------
# 2. Calculate available generator capacities
# --------------------------------------------------

def get_generator_capacities(PG, connected_nodes):

    # Define the maximum capacity and availability of each generator type.
    generator_data = {
        "solar":   {"capacity": 100, "availability": 0.234},
        "wind":    {"capacity": 150, "availability": 0.343},
        "hydro":   {"capacity": 100, "availability": 0.345},
        "nuclear": {"capacity": 500, "availability": 0.923},
        "thermal": {"capacity": 400, "availability": 0.87}
    }

    generators = []

    # Check each connected node and calculate its available capacity.
    for node in connected_nodes:
        generator_type = PG.nodes[node].get("Type")

        if generator_type in generator_data:

            capacity = generator_data[generator_type]["capacity"]
            availability = generator_data[generator_type]["availability"]

            # Adjust the maximum capacity based on generator availability.
            available_capacity = capacity * availability

            generators.append({
                "type": generator_type,
                "capacity": available_capacity
            })

    return generators


# --------------------------------------------------
# 3. Calculate datacenter electricity consumption
# --------------------------------------------------

def calculate_datacenter_energy(n_gpu=16384):

    # Estimate the total power required by all GPUs in MW.
    gpu_power = n_gpu * 1275 / 1_000_000

    # Account for cooling and other facility electricity using PUE.
    pue = 1.36

    # Estimate the average percentage of GPU power being used.
    load_factor = 0.80

    # Calculate the datacenter's average power demand in MW.
    datacenter_power = gpu_power * pue * load_factor

    # Convert average power demand into daily energy consumption.
    daily_energy = datacenter_power * 24

    return datacenter_power, daily_energy


# --------------------------------------------------
# 4. Calculate background electricity demand
# --------------------------------------------------

def calculate_background_demand(generators):

    # Calculate the total available capacity of connected generators.
    total_capacity = sum(
        generator["capacity"] for generator in generators
    )

    # Estimate that other electricity users consume 60% of this capacity.
    background_demand = total_capacity * 0.60

    # Add daily variation to represent changes in electricity demand.
    background_demand *= random.uniform(0.9, 1.1)

    return background_demand


# --------------------------------------------------
# 5. Calculate emissions from electricity generation
# --------------------------------------------------

def calculate_emissions(generation, generator_type):

    # Define the emissions produced by each generator type in kg CO2e/MWh.
    emission_factors = {
        "solar": 48,
        "wind": 11,
        "hydro": 24,
        "nuclear": 12,
        "thermal": 490
    }

    # Convert the generator's power output from MW into daily MWh.
    generation_energy = generation * 24

    # Estimate emissions using the generator's emission factor.
    emissions = generation_energy * emission_factors[generator_type]

    return generation_energy, emissions


# --------------------------------------------------
# 6. Dispatch generators to meet electricity demand
# --------------------------------------------------

def dispatch_generators(generators, total_demand):

    # Define the order in which generators are used to meet demand.
    merit_order = ["wind", "solar", "hydro", "nuclear", "thermal"]

    total_generation = 0
    total_emissions = 0

    # Keep track of the electricity demand that has not been met.
    remaining_demand = total_demand

    # Use each generator type according to the defined merit order.
    for generator_type in merit_order:

        for generator in generators:

            if generator["type"] == generator_type:

                # Limit generation to the available capacity or remaining demand.
                generation = min(
                    generator["capacity"],
                    remaining_demand
                )

                # Calculate the energy generated and resulting emissions.
                generation_energy, emissions = calculate_emissions(
                    generation, generator_type
                )

                total_generation += generation_energy
                total_emissions += emissions

                # Subtract the generated power from the remaining demand.
                remaining_demand -= generation

        # Stop dispatching generators once demand has been met.
        if remaining_demand <= 0:
            break

    return total_generation, total_emissions, remaining_demand


# --------------------------------------------------
# 7. Account for transmission losses
# --------------------------------------------------

def calculate_transmission_losses(daily_energy):

    # Define the assumed percentage of electricity lost during transmission.
    transmission_loss = 0.0487

    # Increase the required energy to account for electricity lost in transit.
    energy_with_losses = daily_energy / (1 - transmission_loss)

    return energy_with_losses


# --------------------------------------------------
# 8. Simulate one day of datacenter operation
# --------------------------------------------------

def simulate_training_run(PG, day, n_gpu=16384):

    # Identify the power grid connected to the datacenter.
    connected_nodes = get_connected_generators(PG)

    # Calculate the available capacity of each connected generator.
    generators = get_generator_capacities(PG, connected_nodes)

    # Calculate the datacenter's average power demand and daily energy use.
    datacenter_power, daily_energy = calculate_datacenter_energy(n_gpu)

    # Estimate the electricity demand from other users on the grid.
    background_demand = calculate_background_demand(generators)

    # Combine the datacenter's demand with the background demand.
    total_demand = background_demand + datacenter_power

    # Dispatch generators and calculate total generation and emissions.
    total_generation, total_emissions, remaining_demand = (
        dispatch_generators(generators, total_demand)
    )

    # Account for electricity lost during transmission.
    energy_with_losses = calculate_transmission_losses(daily_energy)

    # Return the results for the simulated day.
    return {
        "day": day,
        "energy_MWh": daily_energy,
        "energy_with_losses_MWh": energy_with_losses,
        "generation_MWh": total_generation,
        "emissions_kg": total_emissions,
        "unmet_demand_MW": remaining_demand
    }


    results = []

    for day in range(1, 31):
        daily_results = simulate_training_run(PG, day)
        results.append(daily_results)
