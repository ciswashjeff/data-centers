import random

# GPU counts based on data center size.
GPU_SIZES = {
    "small": 1024,
    "medium": 8192,
    "large": 16384
}

# Fixed GPU count for the default (medium) version.
N_GPU = 8192


def aitraining_sized(PG, node_id, day, training_runs=(1, 5), training_hours=1):
    """Uses the node's 'Size' attribute (small/medium/large, default medium)."""

    # Data center assumptions.
    gpu_power = 0.700
    utilization = 0.80
    pue = 1.54

    data = PG.nodes[node_id]

    # Only data centers train AI models.
    if data.get("Type") != "datacenter":
        return None

    # Determine data center size.
    size = str(data.get("Size", "medium")).lower()
    if size not in GPU_SIZES:
        raise ValueError(f"Unknown data center size: {size}")
    n_gpu = GPU_SIZES[size]

    # Randomly determine how many times training occurs.
    runs = random.randint(*training_runs)
    operating_hours = runs * training_hours

    # Electricity consumption in MWh.
    energy_mwh = (
        n_gpu * gpu_power * utilization
        * operating_hours * pue / 1000
    )

    # CO2 emissions using this node's emission rate.
    co2_rate = data.get("CO2_rate", 0.437)
    co2_emissions = energy_mwh * co2_rate

    return {
        "node": node_id,
        "day": day,
        "size": size,
        "gpu_count": n_gpu,
        "training_runs": runs,
        "energy_mwh": energy_mwh,
        "co2_emissions_tonnes": co2_emissions
    }


def aitraining_default(PG, node_id, day, training_runs=(1, 5), training_hours=1):
    """Ignores size; every data center is medium (8,192 GPUs)."""

    # Data center assumptions.
    gpu_power = 0.700
    utilization = 0.80
    pue = 1.54

    data = PG.nodes[node_id]

    # Only data centers train AI models.
    if data.get("Type") != "datacenter":
        return None

    # Randomly determine how many times training occurs.
    runs = random.randint(*training_runs)
    operating_hours = runs * training_hours

    # Electricity consumption in MWh.
    energy_mwh = (
        N_GPU * gpu_power * utilization
        * operating_hours * pue / 1000
    )

    # CO2 emissions using this node's emission rate.
    co2_rate = data.get("CO2_rate", 0.437)
    co2_emissions = energy_mwh * co2_rate

    return {
        "node": node_id,
        "day": day,
        "gpu_count": N_GPU,
        "training_runs": runs,
        "energy_mwh": energy_mwh,
        "co2_emissions_tonnes": co2_emissions
    }
