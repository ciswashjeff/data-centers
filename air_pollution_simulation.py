"""Hourly emission/transport, daily EnviroGrid history and visualization.

history[day][row][col] is modeled CO2 tonnes per cell (daily mean of
hour-end masses by default; choose daily_output="end" for midnight snapshots).
Existing Gaussian puffs persist even when outside the county.

Default plant_mode="scenario" hypothetically operates listed fossil plants,
including non-OP sites; missing fossil capacity uses an explicit assumed 25 MW.
Use plant_mode="reported" for the original dataset OP-only filter. Neither is
verified contemporary dispatch. Capacity factors determine stochastic baseline
operating hours; additional AI demand is dispatched against spare fossil MW.
Unmet local demand is not emitted locally. No on-site AI CO2 is assumed.
Hourly wind direction uses the updated direction Markov chain; wind speed
uses the daily mean speed chain. No SciPy or new input files required.
CO2 is a tracer here, not calibrated air quality or ground-level exposure.
"""
from math import ceil, cos, floor, pi, sin, sqrt
from pathlib import Path

import numpy as np
import random
import warnings
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.widgets import Slider

import functions as project_functions
from enviro_Grid_generator_from_census import MILE_IN_METERS, read_county
from power_plant_locations import get_county_power_plants


COMPASS_DIRECTIONS = {
    "N": 0., "NNE": 22.5, "NE": 45., "ENE": 67.5,
    "E": 90., "ESE": 112.5, "SE": 135., "SSE": 157.5,
    "S": 180., "SSW": 202.5, "SW": 225., "WSW": 247.5,
    "W": 270., "WNW": 292.5, "NW": 315., "NNW": 337.5,
}


def load_county(county_code="125", side_miles=0.3):
    """Find the county grid geometry and ALL county plants, including inactive."""
    if not np.isfinite(side_miles) or side_miles <= 0:
        raise ValueError("side_miles must be positive")
    county_code = str(county_code).zfill(3)
    blocks = read_county(county_code)
    xmin, ymin, xmax, ymax = blocks.total_bounds
    cell_m = float(side_miles) * MILE_IN_METERS
    left = floor(xmin / cell_m) * cell_m
    bottom = floor(ymin / cell_m) * cell_m
    rows = max(1, ceil((ymax - bottom) / cell_m))
    cols = max(1, ceil((xmax - left) / cell_m))

    plants = get_county_power_plants(
        county_code=county_code, side_miles=side_miles, operating_only=False
    )
    for plant in plants:
        r, c = int(plant["row"]), int(plant["col"])
        if not (0 <= r < rows and 0 <= c < cols):
            raise ValueError(f"Plant {plant['name']!r} at ({r}, {c}) outside grid")
    return {
        "plants": plants, "shape": (rows, cols), "cell_m": cell_m,
        "boundary": blocks.geometry.union_all(), "left": left, "bottom": bottom,
        "side_miles": side_miles, "blocks": blocks,
    }


PLANT_TYPES = {
    "coal": (0.488, 1.050),
    "natural_gas_combined": (0.587, 0.437),
    "natural_gas_turbine": (0.136, 0.437),
    "oil": (0.105, 1.109),
    "nuclear": (0.911, 0.0),
    "hydro": (0.344, 0.0),
    "wind": (0.338, 0.0),
    "solar": (0.240, 0.0),
    "biomass": (0.584, None),
    "geothermal": (0.659, None),
}
GPU_SIZES = {"small": 1024, "medium": 8192, "large": 16384}
DATA_CENTERS = "DataCenterProjectTrackingAllProjects.csv"


def classify_plant(value):
    t = str(value).lower().replace("-", "_")
    if t in PLANT_TYPES:
        return t
    if "natural gas" in t or "natural_gas" in t:
        return "natural_gas_combined" if "combined" in t else "natural_gas_turbine"
    for key, words in [("coal", ("coal",)), ("oil", ("petroleum", "oil")),
                       ("nuclear", ("nuclear",)), ("hydro", ("hydro",)),
                       ("wind", ("wind",)), ("solar", ("solar", "photovoltaic")),
                       ("biomass", ("biomass", "wood", "landfill")),
                       ("geothermal", ("geothermal",))]:
        if any(word in t for word in words):
            return key
    return None


def load_data_centers(county, permit_status=None, sizes=None):
    sizes = sizes or {}
    df = pd.read_csv(DATA_CENTERS)
    for col in ("Longitude", "Latitude"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Longitude", "Latitude", "ProjectID"])
    df = df[df.Longitude.between(-180, 180) & df.Latitude.between(-90, 90)]
    if permit_status is not None:
        df = df[df.PermitStatus.astype(str).str.strip().str.lower() == permit_status.lower().strip()]
    geo = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.Longitude, df.Latitude), crs="EPSG:4326")
    geo = geo.to_crs(county["blocks"].crs)
    geo = geo[geo.geometry.intersects(county["boundary"])].drop_duplicates("ProjectID")
    centers = []
    for _, d in geo.iterrows():
        node = f"DC_{int(d.ProjectID)}"
        r = floor((d.geometry.y - county["bottom"])/county["cell_m"])
        c = floor((d.geometry.x - county["left"])/county["cell_m"])
        if not (0 <= r < county["shape"][0] and 0 <= c < county["shape"][1]):
            continue
        size = str(sizes.get(node, "medium")).lower()
        if size not in GPU_SIZES:
            raise ValueError(f"Unknown size: {size}")
        centers.append(dict(name=d.ProjectName, node=node, row=r, col=c,
                            size=size, status=str(d.PermitStatus), Type="datacenter"))
    return centers


FOSSIL = {"coal", "oil", "natural_gas_combined", "natural_gas_turbine"}


def hourly_training_demand(centers, rng, runs=(1, 5), hours=1, by_center=False):
    """Schedule non-overlapping training sessions and return 24 hourly MWh."""
    if not (len(runs) == 2 and all(isinstance(x, int) for x in runs)
            and 0 <= runs[0] <= runs[1] and np.isfinite(hours)
            and hours >= 0 and runs[1]*hours <= 24):
        raise ValueError("Training must fit within one day")
    demand = np.zeros(24)
    profiles = {}
    for center in centers:
        profile = profiles[center["node"]] = np.zeros(24)
        count = rng.randint(*runs)
        if count == 0 or hours == 0:
            continue
        mw = GPU_SIZES[center["size"]]*0.700*0.80*1.54/1000
        # Randomly distribute the free time between sessions. Sessions never
        # overlap on the same GPU cluster; fractional hours are supported.
        free = 24-count*hours
        offsets = sorted(rng.uniform(0, free) for _ in range(count))
        for i, offset in enumerate(offsets):
            start = offset+i*hours
            end = min(24, start+hours)
            for h in range(int(start), min(24, ceil(end))):
                profile[h] += mw*max(0, min(end, h+1)-max(start, h))
        demand += profile
    return (demand, profiles) if by_center else demand


def prepare_plants(plants, plant_mode, plant_overrides, scenario_capacity_mw):
    """Resolve status, fuel, capacity and emission rates once, before dispatch."""
    if plant_mode not in ("scenario", "reported"):
        raise ValueError("plant_mode must be 'scenario' or 'reported'")
    if scenario_capacity_mw is not None and (not np.isfinite(scenario_capacity_mw) or scenario_capacity_mw <= 0):
        raise ValueError("scenario_capacity_mw must be positive or None")
    prepared = []
    for p in plants:
        override = (plant_overrides or {}).get(p["name"], {})
        kind = override.get("plant_type", classify_plant(p.get("type", "")))
        cf, rate = PLANT_TYPES.get(kind, (None, None))
        cf, rate = override.get("capacity_factor", cf), override.get("co2_rate", rate)
        reported = str(p.get("status", "")).strip().upper() == "OP"
        eligible = override.get("enabled", reported or (plant_mode == "scenario" and kind in FOSSIL))
        if not eligible:
            continue
        raw = override.get("capacity_mw", p.get("capacity_mw"))
        cap = float(raw) if raw is not None else 0.0
        assumed = False
        if not np.isfinite(cap) or cap <= 0:
            if plant_mode == "scenario" and kind in FOSSIL and scenario_capacity_mw is not None:
                cap = float(scenario_capacity_mw)
                assumed = True
            else:
                warnings.warn(f"No valid capacity for {p['name']}; excluded")
                continue
        if cf is None or rate is None:
            warnings.warn(f"No known emission factors for {p['name']}; excluded (override if known)")
            continue
        if not np.isfinite(cf) or not 0 <= cf <= 1 or not np.isfinite(rate) or rate < 0:
            raise ValueError(f"Invalid factors for {p['name']}")
        prepared.append({**p, "kind": kind, "capacity_mw": cap, "cf": cf,
                         "rate": rate, "reported": reported, "assumed_capacity": assumed})
    return prepared


def baseline_schedule(plant, rng, hours_window):
    """Random contiguous block of baseline operation, E[hours] = 24*CF
    when all 24 hours are permitted. The daily capacity factor is an average,
    not a guarantee of the same hours every day.
    """
    start, stop = hours_window
    if not (isinstance(start, int) and isinstance(stop, int) and 0 <= start < stop <= 24):
        raise ValueError("operating_hours values must be (start, stop), 0 <= start < stop <= 24")
    expected = (stop-start)*plant["cf"]
    n = floor(expected) + int(rng.random() < expected-floor(expected))
    out = np.zeros(24)
    if n:
        first = rng.randint(start, stop-n)
        out[first:first+n] = plant["capacity_mw"]
    return out


def hourly_dispatch(plants, shape, baseline, windows, hour, demand):
    """One hour: baseline + incremental AI MWh, with no double counting.
    Flexible fossil plants may be called outside baseline hours, but only
    inside the allowed window. Instant ramping is a scenario assumption.
    """
    emissions = np.zeros(shape)
    spare = []
    for p, schedule, (start, stop) in zip(plants, baseline, windows):
        base = schedule[hour]
        spare.append(max(0, p["capacity_mw"]-base) if p["kind"] in FOSSIL and start <= hour < stop else 0.)
    total = sum(spare)
    served = min(float(demand), total)
    running = []
    for p, schedule, avail in zip(plants, baseline, spare):
        generation = schedule[hour] + (served*avail/total if total else 0.)
        if generation > 0:
            running.append(p["name"])
        emissions[int(p["row"]), int(p["col"])] += generation*p["rate"]
    return emissions, float(demand)-served, running


def wind_displacement_cells(wind_direction, wind_speed_km_h,
                            hours, cell_size_km, wind_direction_is_from=True):
    """Wind displacement (row, col) in cells; row increases toward NORTH."""
    direction = str(wind_direction).upper().strip()
    if direction not in COMPASS_DIRECTIONS:
        raise ValueError(f"Unknown compass direction {direction!r}")
    if not np.isfinite(wind_speed_km_h) or wind_speed_km_h < 0:
        raise ValueError("Wind speed must be nonnegative km/h")
    if hours <= 0 or cell_size_km <= 0:
        raise ValueError("hours and cell size must be positive")
    bearing = COMPASS_DIRECTIONS[direction] * pi / 180.0
    distance = float(wind_speed_km_h) * hours / cell_size_km
    sign = -1 if wind_direction_is_from else 1
    return sign * distance * cos(bearing), sign * distance * sin(bearing)


def _initialize_cached_climate_if_present():
    """Support the zero-probability fallback inside nextAvgWindSpeed()."""
    if getattr(project_functions, "climateData", None) is not None:
        return
    path = Path("markov_chains/cached_climate_data.csv")
    if path.is_file():
        import pandas as pd
        project_functions.climateData = pd.read_csv(path, skiprows=1)


# One puff is [ROW, COL, VAR_ROW, VAR_CROSS, VAR_COL, MASS].
# Variances are measured in cell^2, positions in cell coordinates.
PUFF_ROW, PUFF_COL, PUFF_VR, PUFF_VRC, PUFF_VC, PUFF_MASS = range(6)


def _advance_puffs(puffs, delta_row, delta_col, diffusion_variance, survival):
    """Advect/diffuse EXISTING pollution, keeping it outside county bounds."""
    if len(puffs):
        puffs[:, PUFF_ROW] += delta_row
        puffs[:, PUFF_COL] += delta_col
        puffs[:, PUFF_VR] += diffusion_variance
        puffs[:, PUFF_VC] += diffusion_variance
        puffs[:, PUFF_MASS] *= survival
    return puffs


def _emit_puffs(puffs, hourly_emissions, delta_row, delta_col,
                source_sigma_cells, hourly_diffusion_var):
    """Release new pollutants during each hour at all currently running plants.

    Uniform emission times during the hour give a mean displacement of half
    an hour and a displacement covariance = (u*u^T)/12. Existing pollution
    is stored in SEPARATE puffs so it continues moving on later days.
    """
    rr, cc = np.nonzero(hourly_emissions > 0)
    if not rr.size:
        return puffs
    mass_per_hour = hourly_emissions[rr, cc]
    baseline_var = source_sigma_cells ** 2 + hourly_diffusion_var / 2.0
    releases = np.column_stack((
        rr + delta_row * 0.5,
        cc + delta_col * 0.5,
        np.full(rr.size, baseline_var + delta_row**2 / 12.0),
        np.full(rr.size, delta_row * delta_col / 12.0),
        np.full(rr.size, baseline_var + delta_col**2 / 12.0),
        mass_per_hour,
    ))
    return np.concatenate((puffs, releases), axis=0)


def rasterize_puffs(puffs, region, pixel_step=1.0, max_radius_sigma=4.0):
    """Render persistent puffs into a 2D array at geographic-grid positions.

    region=(row_min,row_max,col_min,col_max), in ORIGINAL EnviroGrid cells.
    pixel_step=1 produces a county-resolution array; >1 produces a coarser
    regional *display*, with values in the same index-per-base-cell units.
    Puffs are NOT deleted if they fall outside region.
    """
    rmin, rmax, cmin, cmax = map(float, region)
    if pixel_step <= 0 or rmax <= rmin or cmax <= cmin:
        raise ValueError("Invalid raster bounds/pixel size")
    nrows = ceil((rmax - rmin) / pixel_step)
    ncols = ceil((cmax - cmin) / pixel_step)
    out = np.zeros((nrows, ncols), dtype=float)
    if len(puffs) == 0:
        return out

    # Ignore distant puffs only for rasterization, not for transport.
    var = np.maximum(puffs[:, 2]+np.abs(puffs[:, 3]), puffs[:, 4]+np.abs(puffs[:, 3]))
    rad = max_radius_sigma*np.sqrt(var + max(0., (pixel_step**2-1.)/12.))
    mask = ((puffs[:, 0]+rad >= rmin) & (puffs[:, 0]-rad <= rmax)
            & (puffs[:, 1]+rad >= cmin) & (puffs[:, 1]-rad <= cmax))
    for row, col, vr, vrc, vc, mass in puffs[mask]:
        if mass <= 0:
            continue
        # The positive-definite 2D covariance is preserved as the puff ages.
        # For a coarse display, average spatial concentration over a pixel.
        # (The base-cell raster does not need this extra display smoothing.)
        display_variance = max(0.0, (pixel_step**2 - 1.0) / 12.0)
        a, b, d = vr + display_variance, vrc, vc + display_variance
        det = a*d - b*b
        if det <= 0:
            continue
        max_sd = sqrt(max(a + abs(b), d + abs(b)))
        radius = max_radius_sigma * max_sd
        i0 = max(0, floor((row - radius - rmin) / pixel_step))
        i1 = min(nrows, ceil((row + radius - rmin) / pixel_step))
        j0 = max(0, floor((col - radius - cmin) / pixel_step))
        j1 = min(ncols, ceil((col + radius - cmin) / pixel_step))
        if i1 <= i0 or j1 <= j0:
            continue
        # Cell centers match original integer-indexed plant positions.
        rgrid = rmin + (np.arange(i0, i1) + 0.5)*pixel_step - 0.5
        cgrid = cmin + (np.arange(j0, j1) + 0.5)*pixel_step - 0.5
        dy = rgrid[:, None] - row
        dx = cgrid[None, :] - col
        exponent = -0.5*(d*dy**2 - 2*b*dy*dx + a*dx**2)/det
        out[i0:i1, j0:j1] += mass/(2*pi*sqrt(det)) * np.exp(exponent)
    return out


def simulate_air_pollution(
    steps=30, county_code="125", side_miles=0.3,
    initial_wind_direction="E", initial_wind_speed=5.0,
    use_markov_wind=True, use_markov_wind_speed=True,
    wind_direction_is_from=True,
    eddy_diffusivity_km2_h=1.50, source_plume_sigma_km=1.00,
    daily_retention=1.0, operating_days=None, operating_hours=None,
    permit_status=None, sizes=None, active_center_ids=None,
    training_runs=(1, 5), training_hours=1, seed=None,
    plant_overrides=None, visualize=True,
    plant_mode="scenario", scenario_capacity_mw=25.0,
    daily_output="mean", verbose=True,
):
    """Return ONLY a list of daily 2D lists; optionally show the day slider.

    operating_days = {plant_name: (first_day, last_day_or_None)} (inclusive).
    operating_hours = {plant_name: (start_hour, stop_hour)} (stop exclusive).
    plant_overrides = {plant_name: {"enabled": True, "capacity_mw": 100,
                                    "plant_type": "natural_gas_combined"}}
    Override factors and status only for explicitly modeled scenarios.
    Default daily_output="mean" shows average hourly mass, including plumes
    that crossed the county earlier that day. "end" shows the final hour.
    """
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if not 0 <= daily_retention <= 1:
        raise ValueError("daily_retention must be in [0,1]")
    if not np.isfinite(eddy_diffusivity_km2_h) or eddy_diffusivity_km2_h < 0:
        raise ValueError("Eddy diffusivity must be nonnegative")
    if not np.isfinite(source_plume_sigma_km) or source_plume_sigma_km <= 0:
        raise ValueError("Initial plume width must be positive")
    if daily_output not in ("mean", "end"):
        raise ValueError("daily_output must be 'mean' or 'end'")
    county = load_county(county_code, side_miles)
    shape, plants = county["shape"], county["plants"]
    prepared = prepare_plants(plants, plant_mode, plant_overrides, scenario_capacity_mw)
    centers = load_data_centers(county, permit_status, sizes)
    active_centers = centers if active_center_ids is None else [d for d in centers if d["node"] in active_center_ids]
    rng = random.Random(seed)
    # Existing weather functions use global random generators, separately.
    # A supplied seed also makes those common random generators reproducible.
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed % (2**32))
    winds, speeds, demands, unmet, emitted, running_days = [], [], [], [], [], []
    center_days = []
    cell_km = county["cell_m"]/1000.0
    hourly_diffusion_var = 2.0 * eddy_diffusivity_km2_h / cell_km**2
    source_sigma_cells = source_plume_sigma_km / cell_km
    hourly_survival = daily_retention**(1.0/24.0)
    operation = operating_days or {}
    hours = operating_hours or {}
    puffs = np.empty((0, 6), dtype=float)
    history = []
    wind = str(initial_wind_direction).strip().upper()
    speed = float(initial_wind_speed)
    if use_markov_wind_speed:
        _initialize_cached_climate_if_present()
    if verbose:
        print(f"Plant mode: {plant_mode}; {len(active_centers)} hypothetical active data centers")
        for p in prepared:
            status = "dataset OP" if p["reported"] else "hypothetical activation"
            cap = " (assumed capacity)" if p["assumed_capacity"] else ""
            print(f"  {p['name']}: {status}, {p['kind']}, {p['capacity_mw']:g} MW{cap}, CF={p['cf']:.3f}, CO2={p['rate']:g}")
    if not any(p["rate"] > 0 and p["capacity_mw"] > 0 for p in prepared):
        warnings.warn("No eligible local CO2-emitting plants: a zero plume is expected. "
                      "Check fuel types/capacities or use explicit hypothetical overrides.")
    region = (0., shape[0], 0., shape[1])
    for day in range(1, steps+1):
        # Your wind SPEED chain was trained on DAILY averages.
        if day > 1 and use_markov_wind_speed:
            speed = float(project_functions.nextAvgWindSpeed(speed))
        active = [p for p in prepared if day >= operation.get(p["name"], (1, None))[0]
                  and (operation.get(p["name"], (1, None))[1] is None
                       or day <= operation[p["name"]][1])]
        windows = [hours.get(p["name"], (0, 24)) for p in active]
        schedules = [baseline_schedule(p, rng, window) for p, window in zip(active, windows)]
        demand, profiles = hourly_training_demand(active_centers, rng, training_runs, training_hours, by_center=True)
        served_fraction = np.zeros(24)
        daily_grid = np.zeros(shape)
        directions = []
        daily_unmet = daily_emitted = 0.
        running = set()
        for hour in range(24):
            # The updated wind DIRECTION chain was trained on consecutive
            # hours; transition every hour, including across midnight.
            if (day > 1 or hour > 0) and use_markov_wind:
                wind = str(project_functions.nextWindDir(wind)).strip().upper()
            directions.append(wind)
            dr, dc = wind_displacement_cells(wind, speed, 1., cell_km, wind_direction_is_from)
            source, shortfall, online = hourly_dispatch(active, shape, schedules, windows, hour, demand[hour])
            served_fraction[hour] = np.clip((demand[hour] - shortfall) / demand[hour], 0, 1) if demand[hour] > 0 else 0.
            daily_unmet += shortfall
            daily_emitted += float(source.sum())
            running.update(online)
            _advance_puffs(puffs, dr, dc, hourly_diffusion_var, hourly_survival)
            puffs = _emit_puffs(puffs, source, dr, dc, source_sigma_cells, hourly_diffusion_var)
            if daily_output == "mean":
                daily_grid += rasterize_puffs(puffs, region)/24.
        if daily_output == "end":
            daily_grid = rasterize_puffs(puffs, region)
        history.append(daily_grid.tolist())
        # Most frequent hourly wind direction; ties use first observed.
        winds.append(max(dict.fromkeys(directions), key=directions.count))
        speeds.append(speed)
        demands.append(float(demand.sum()))
        unmet.append(daily_unmet)
        emitted.append(daily_emitted)
        running_days.append(running)
        # Allocate locally supplied energy proportionally to coincident requests.
        # This is an energy-accounting assumption, not a measured power flow.
        day_centers = {}
        for d in centers:
            profile = profiles.get(d["node"], np.zeros(24))
            supplied = profile * served_fraction
            mw = GPU_SIZES[d["size"]]*0.700*0.80*1.54/1000
            day_centers[d["node"]] = {"requested": float(profile.sum()),
                "served": float(supplied.sum()), "training_hours": float(profile.sum()/mw),
                "equivalent_served_hours": float(supplied.sum()/mw),
                "hourly_requested": profile, "hourly_served": supplied}
        center_days.append(day_centers)
        if verbose:
            print(f"Day {day:02}: {len(running)} plants ran | AI {demand.sum():.1f} MWh | "
                  f"not supplied locally {daily_unmet:.1f} MWh | emitted {daily_emitted:.1f} t | "
                  f"grid max {daily_grid.max():.4g} t/cell")
            for d in centers:
                q = day_centers[d["node"]]
                print(f"  {d['node']} {d['name']}: {q['training_hours']:.2f} h requested | "
                      f"{q['requested']:.2f} MWh requested | {q['served']:.2f} MWh locally supplied")
    if visualize:
        show_step_graph(history, {**county, "centers": centers, "winds": winds,
                        "speeds": speeds, "demands": demands, "unmet": unmet,
                        "emitted": emitted, "running": running_days, "prepared": prepared,
                        "center_days": center_days,
                        "plant_mode": plant_mode, "daily_output": daily_output,
                        "wind_direction_is_from": wind_direction_is_from})
    return history


def _draw_county_outline(ax, geometry, left, bottom, cell_m):
    """Plot county boundary in row/column coordinates of the pollution grid."""
    if geometry.geom_type == "Polygon":
        polys = [geometry]
    elif geometry.geom_type == "MultiPolygon":
        polys = list(geometry.geoms)
    else:
        polys = [g for g in geometry.geoms if g.geom_type == "Polygon"]

    for poly in polys:
        for ring in [poly.exterior, *poly.interiors]:
            xy = np.asarray(ring.coords)
            ax.plot((xy[:, 0] - left) / cell_m - 0.5,
                    (xy[:, 1] - bottom) / cell_m - 0.5,
                    color="white", linewidth=1.5, zorder=4)


def show_step_graph(history, details, show_plant_names=False):
    """County outlined; plot ALL plants + slider with daily plume size/wind."""
    if not history:
        raise ValueError("No simulation steps to plot")
    rows, cols = details["shape"]
    plants = details["plants"]
    # Show the full rectangular model, including the plume just outside the
    # county, while drawing the actual county boundary clearly on top.
    peak = max(float(np.max(step)) for step in history)
    fig, ax = plt.subplots(figsize=(11, 8))
    fig.subplots_adjust(bottom=0.34, right=0.86, top=0.82)
    ax.set_facecolor("#24272d")

    image = ax.imshow(
        history[0], origin="lower", cmap="inferno", interpolation="nearest",
        norm=PowerNorm(gamma=0.4, vmin=0, vmax=max(peak, 1e-12)),
    )
    fig.colorbar(image, ax=ax, label="Modeled CO2 tonnes per cell (" + ("daily mean" if details["daily_output"] == "mean" else "day end") + ")")
    _draw_county_outline(
        ax, details["boundary"], details["left"],
        details["bottom"], details["cell_m"],
    )

    # Distinguish hypothetical availability from dataset status and actual
    # simulated operation (green ring updated with the day slider).
    eligible_names = {p["name"] for p in details["prepared"]}
    op_plants = [p for p in plants if str(p.get("status", "")).strip().upper() == "OP"]
    scenario_plants = [p for p in plants if p["name"] in eligible_names and p not in op_plants]
    other_plants = [p for p in plants if p not in op_plants and p not in scenario_plants]
    for group, marker, color, label in [
        (other_plants, "x", "cyan", "Not enabled"),
        (op_plants, "o", "white", "Dataset OP"),
        (scenario_plants, "^", "orange", "Hypothetical plant"),
    ]:
        if group:
            ax.scatter([p["col"] for p in group], [p["row"] for p in group],
                       marker=marker, color=color, s=50, zorder=6, label=label)
    running_markers = ax.scatter([], [], s=115, facecolors="none", edgecolors="lime",
                                linewidths=1.6, zorder=8, label="Ran during day")

    if show_plant_names:
        for p in plants:
            ax.annotate(str(p["name"]), (p["col"], p["row"]),
                        xytext=(5, 4), textcoords="offset points", fontsize=7)

    centers = details["centers"]
    if centers:
        ax.scatter([d["col"] for d in centers], [d["row"] for d in centers],
                   marker="s", facecolors="none", edgecolors="deepskyblue", s=65,
                   zorder=8, label="Data center location / idle")
    dc_powered = ax.scatter([], [], marker="s", color="deepskyblue", edgecolors="white",
                           s=95, zorder=9, label="AI demand fully supplied locally")
    dc_short = ax.scatter([], [], marker="s", color="magenta", edgecolors="white",
                         s=95, zorder=9, label="AI demand not fully supplied locally")
    dc_labels = [ax.annotate("", (d["col"], d["row"]), xytext=(7, -12),
                     textcoords="offset points", fontsize=7, color="white", zorder=10,
                     bbox=dict(facecolor="#24272d", edgecolor="none", alpha=.85, pad=2))
                 for d in centers]
    activity_ax = fig.add_axes([0.14, 0.12, 0.70, 0.13])
    ax.legend(loc="upper right", fontsize=8)
    ax.set_xlim(-0.5, cols - 0.5)
    ax.set_ylim(-0.5, rows - 0.5)
    ax.set_aspect("equal")
    ax.set_xlabel("EnviroGrid column (west to east)")
    ax.set_ylabel("EnviroGrid row (south to north)")

    def update_title(day_index):
        wind = details["winds"][day_index]
        speed = details["speeds"][day_index]
        label = "from" if details["wind_direction_is_from"] else "toward"
        active = [p for p in plants if p["name"] in details["running"][day_index]]
        running_markers.set_offsets(np.array([[p["col"], p["row"]] for p in active]).reshape(-1, 2))
        center_data = details["center_days"][day_index]
        full, short = [], []
        for d, label_artist in zip(centers, dc_labels):
            q = center_data[d["node"]]
            requested, served = q["requested"], q["served"]
            if requested > 1e-9:
                (full if served >= requested - 1e-8 else short).append([d["col"], d["row"]])
            label_artist.set_text(f"{d['node']} | {q['training_hours']:.1f} h requested\n"
                                  f"{served:.1f}/{requested:.1f} MWh local")
        dc_powered.set_offsets(np.asarray(full).reshape(-1, 2))
        dc_short.set_offsets(np.asarray(short).reshape(-1, 2))
        activity_ax.clear()
        requested_hourly = sum((q["hourly_requested"] for q in center_data.values()), np.zeros(24))
        supplied_hourly = sum((q["hourly_served"] for q in center_data.values()), np.zeros(24))
        activity_ax.bar(np.arange(24), requested_hourly, color="#e1a3ce", label="Requested AI energy")
        activity_ax.bar(np.arange(24), supplied_hourly, color="#159bc4", label="Locally supplied")
        activity_ax.set(xlim=(-.5, 23.5), xticks=[0, 4, 8, 12, 16, 20, 23],
                        xlabel="Hour of selected day", ylabel="MWh")
        activity_ax.legend(loc="upper right", fontsize=7)
        activity_ax.tick_params(labelsize=8)
        fig.suptitle(
            f"County CO2 — {details['plant_mode']} mode — Day {day_index + 1}/{len(history)}\n"
            f"Dominant wind {label} {wind} | daily mean {speed:.1f} km/h | {len(active)} plants ran\n"
            f"Emitted: {details['emitted'][day_index]:.1f} t | AI: {details['demands'][day_index]:.1f} MWh | "
            f"Not supplied locally: {details['unmet'][day_index]:.1f} MWh",
            fontsize=11, y=0.97,
        )

    update_title(0)
    if len(history) == 1:
        plt.show()
        return
    slider_ax = fig.add_axes([0.19, 0.035, 0.63, 0.025])
    slider = Slider(slider_ax, "Day", 1, len(history), valinit=1, valstep=1)

    def on_step(value):
        i = int(value) - 1
        image.set_data(history[i])
        update_title(i)
        fig.canvas.draw_idle()

    slider.on_changed(on_step)
    fig._air_pollution_slider = slider  # keep widget alive
    plt.show()



if __name__ == "__main__":
    history = simulate_air_pollution(steps=30, plant_mode="scenario", daily_output="mean")
