"""Washington County continuous-emission air pollution (one Python file).

Put beside your existing power_plant_locations.py, functions.py, and
 enviro_Grid_generator_from_census.py; run from the project root:

    python air_pollution_simulation.py

Uses YOUR pre-existing functions (not copies):
    get_county_power_plants(county_code="125", side_miles=0.3,
                            operating_only=False)
    functions.nextWindDir(today_direction)
    functions.nextAvgWindSpeed(today_speed_km_h)

The output is a list of 2D Python lists:
    history[day_index][row][col] = relative air-pollution index

Mathematical basis (not a calibrated atmospheric air-quality prediction):
    John M. Stockie, "The Mathematics of Atmospheric Dispersion Modeling",
    SIAM Review 53(2), 2011, https://doi.org/10.1137/10080991X

    dC/dt + div(u*C) = div(K*grad(C)) + S - lambda*C

Here u comes from wind speed and direction, K is an ASSUMED horizontal eddy
 diffusivity, S injects new emissions continuously while plants operate, and
 lambda represents removal. The Gaussian spreading width increases as
 sigma(t)^2 = sigma_initial^2 + 2*K*t. We use a simplified 2D horizontal
 advection-diffusion model, not Stockie's full 3D Gaussian plume model.

Important limitations:
- Plant capacity (MW) is NOT a measured emission rate. All emission multipliers
  are illustrative until replaced by pollutant-specific factors.
- Wind values are daily means, treated as constant within each simulated day.
- A meteorological wind direction N means wind FROM north, so the plume moves S.
- Unmodeled vertical mixing, atmospheric stability, terrain, stack height,
  chemical reactions and deposition make physical predictions unreliable.
- Pollution may cross the county border and leave the rectangular model grid;
  the county boundary is a geographical overlay, NOT an artificial wall.

Requires numpy, matplotlib, and your existing local GeoPandas GIS inputs.
No SciPy import or installation is needed.
No example data or CSV files are created.
"""

from math import ceil, cos, floor, pi, sin, sqrt
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.widgets import Slider
import numpy as np

import functions as project_functions
from enviro_Grid_generator_from_census import MILE_IN_METERS, read_county
from power_plant_locations import get_county_power_plants


# Compass bearings are clockwise from north (as reported by weather stations).
COMPASS_DIRECTIONS = {
    "N": 0.0, "NNE": 22.5, "NE": 45.0, "ENE": 67.5,
    "E": 90.0, "ESE": 112.5, "SE": 135.0, "SSE": 157.5,
    "S": 180.0, "SSW": 202.5, "SW": 225.0, "WSW": 247.5,
    "W": 270.0, "WNW": 292.5, "NW": 315.0, "NNW": 337.5,
}


def load_county(county_code="125", side_miles=0.3):
    """Load ALL plants and the true county outline on the matching Census grid."""
    if not np.isfinite(side_miles) or side_miles <= 0:
        raise ValueError("side_miles must be positive")

    county_code = str(county_code).zfill(3)
    blocks = read_county(county_code)
    boundary = blocks.geometry.union_all()
    xmin, ymin, xmax, ymax = blocks.total_bounds
    cell_m = side_miles * MILE_IN_METERS
    left = floor(xmin / cell_m) * cell_m
    bottom = floor(ymin / cell_m) * cell_m
    rows = ceil((ymax - bottom) / cell_m)
    cols = ceil((xmax - left) / cell_m)

    # IMPORTANT: False keeps non-operating plants visible on the map;
    # make_emissions_grid() independently checks status == "OP".
    plants = get_county_power_plants(
        county_code=county_code,
        side_miles=side_miles,
        operating_only=False,
    )
    for p in plants:
        r, c = int(p["row"]), int(p["col"])
        if not (0 <= r < rows and 0 <= c < cols):
            raise ValueError(
                f"{p.get('name')}: ({r}, {c}) outside county grid {(rows, cols)}; "
                "check county code and grid resolution"
            )

    return {
        "plants": plants, "boundary": boundary,
        "shape": (rows, cols), "left": left, "bottom": bottom,
        "cell_m": cell_m, "side_miles": side_miles,
    }


def make_emissions_grid(plants, grid_shape, emission_per_mw=1.0,
                        type_emission_factors=None):
    """Daily emission-index input, summed for OP facilities in each cell.

    Each plant's relative daily source = capacity_mw * emission_per_mw *
    type_emission_factors[TYPE]. None of these are measured emissions.
    """
    if not np.isfinite(emission_per_mw) or emission_per_mw < 0:
        raise ValueError("emission_per_mw must be finite and nonnegative")

    result = np.zeros(grid_shape, dtype=float)
    factors = {} if type_emission_factors is None else type_emission_factors
    for p in plants:
        if str(p.get("status", "")).strip().upper() != "OP":
            continue
        capacity = p.get("capacity_mw")
        if capacity is None:
            continue
        capacity = float(capacity)
        if not np.isfinite(capacity) or capacity <= 0:
            continue
        ptype = str(p.get("type", ""))
        factor = float(factors.get(ptype, 1.0))
        if not np.isfinite(factor) or factor < 0:
            raise ValueError(f"Invalid emission factor for plant type {ptype!r}")
        r, c = int(p["row"]), int(p["col"])
        result[r, c] += capacity * emission_per_mw * factor
    return result


def wind_displacement_cells(wind_direction, wind_speed_km_h,
                            hours, cell_size_km, wind_direction_is_from=True):
    """Return (row, column) advection displacement over a number of hours.

    Unlike the old 'move one cell' rule, this uses kilometers/hour and grid
    size. The meteorological convention (FROM direction) is the default.
    """
    direction = str(wind_direction).upper().strip()
    if direction not in COMPASS_DIRECTIONS:
        raise ValueError(f"Unknown wind direction {direction!r}")
    if not np.isfinite(wind_speed_km_h) or wind_speed_km_h < 0:
        raise ValueError("Wind speed must be finite and nonnegative (km/h)")
    if hours <= 0 or cell_size_km <= 0:
        raise ValueError("hours and cell_size_km must be positive")

    theta = COMPASS_DIRECTIONS[direction] * pi / 180.0
    distance_in_cells = wind_speed_km_h * hours / cell_size_km
    sign = -1 if wind_direction_is_from else 1
    # row 0 is SOUTH; column 0 is WEST.
    return (sign * distance_in_cells * cos(theta),
            sign * distance_in_cells * sin(theta))


def _add_bilinear(grid, rows, cols, weights):
    """Put moving-source emissions on fractional grid coordinates.

    Bilinear deposition avoids breaks when wind carries pollution many grid
    cells within an hour. Pollution beyond the model domain is exported.
    """
    nrow, ncol = grid.shape
    r0 = np.floor(rows).astype(int)
    c0 = np.floor(cols).astype(int)
    frac_r = rows - r0
    frac_c = cols - c0
    for offset_r, factor_r in ((0, 1 - frac_r), (1, frac_r)):
        for offset_c, factor_c in ((0, 1 - frac_c), (1, frac_c)):
            rr = r0 + offset_r
            cc = c0 + offset_c
            valid = (rr >= 0) & (rr < nrow) & (cc >= 0) & (cc < ncol)
            if np.any(valid):
                np.add.at(grid, (rr[valid], cc[valid]),
                          weights[valid] * factor_r[valid] * factor_c[valid])


def _gaussian_filter_zero(array, sigma):
    """Gaussian dispersion via a separable NumPy convolution (no SciPy).

    sigma is in GRID CELLS. Beyond the modeled rectangular domain,
    concentration is zero (pollution leaving the domain is not reintroduced).
    The normalized Gaussian approximates horizontal diffusion over a step:
        sigma^2 = 2 * K * dt.
    """
    array = np.asarray(array, dtype=float)
    if sigma <= 1e-12:
        return array.copy()

    radius = max(1, ceil(4.0 * sigma))
    offsets = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel /= kernel.sum()

    result = array
    for axis in (0, 1):
        padded = [(0, 0), (0, 0)]
        padded[axis] = (radius, radius)
        source = np.pad(result, padded, mode="constant")
        new = np.zeros_like(result)
        for i, weight in enumerate(kernel):
            if axis == 0:
                new += weight * source[i:i + result.shape[0], :]
            else:
                new += weight * source[:, i:i + result.shape[1]]
        result = new
    return result


def _shift_integer_zero(array, row_offset, col_offset):
    """Shift a 2D array by whole cells without wrapping at boundaries."""
    nrows, ncols = array.shape
    dest_r0 = max(0, row_offset)
    dest_r1 = min(nrows, nrows + row_offset)
    dest_c0 = max(0, col_offset)
    dest_c1 = min(ncols, ncols + col_offset)
    result = np.zeros_like(array)
    if dest_r1 > dest_r0 and dest_c1 > dest_c0:
        result[dest_r0:dest_r1, dest_c0:dest_c1] = array[
            dest_r0 - row_offset:dest_r1 - row_offset,
            dest_c0 - col_offset:dest_c1 - col_offset,
        ]
    return result


def _shift_bilinear_zero(array, row_offset, col_offset):
    """Transport pollution a fractional number of cells by bilinear weights.

    Unlike np.roll, this does not wrap emissions across the county's grid.
    Positive row = north; positive column = east.
    """
    lower_r = floor(row_offset)
    lower_c = floor(col_offset)
    frac_r = row_offset - lower_r
    frac_c = col_offset - lower_c
    return (
        (1 - frac_r) * (1 - frac_c) * _shift_integer_zero(array, lower_r, lower_c)
        + frac_r * (1 - frac_c) * _shift_integer_zero(array, lower_r + 1, lower_c)
        + (1 - frac_r) * frac_c * _shift_integer_zero(array, lower_r, lower_c + 1)
        + frac_r * frac_c * _shift_integer_zero(array, lower_r + 1, lower_c + 1)
    )


def _continuous_hourly_emissions(daily_emissions, wind_row_cells,
                                 wind_col_cells, cell_size_km,
                                 source_plume_sigma_km, diffusivity_km2_h):
    """Inject a full hour of CONTINUOUS release along the wind trajectory.

    A point emission made 50 minutes ago has traveled farther than one made
    5 minutes ago. Integrate all release times through fractional-cell
    deposits along that path, then Gaussian-blur the resulting source.
    This stops fast winds making isolated stripes one hour apart.
    """
    out = np.zeros_like(daily_emissions)
    source_rows, source_cols = np.nonzero(daily_emissions)
    if not len(source_rows):
        return out

    # Spatial samples <= 0.75 cell apart along the hourly wind trajectory.
    max_cell_displacement = max(abs(wind_row_cells), abs(wind_col_cells))
    samples = max(1, ceil(max_cell_displacement / 0.75))
    fractions = (np.arange(samples, dtype=float) + 0.5) / samples

    for r, c in zip(source_rows, source_cols):
        # One day's source amount is released over 24 hours.
        hour_mass = daily_emissions[r, c] / 24.0
        positions_r = r + fractions * wind_row_cells
        positions_c = c + fractions * wind_col_cells
        _add_bilinear(out, positions_r, positions_c,
                      np.full(samples, hour_mass / samples))

    # Approximate initial horizontal plume width + half an hour of spread.
    # sigma^2 = sigma_0^2 + 2 K t, with mean age t = 0.5 hours.
    sigma_km = sqrt(source_plume_sigma_km ** 2 + diffusivity_km2_h)
    if sigma_km > 0:
        out = _gaussian_filter_zero(out, sigma=sigma_km / cell_size_km)
    return out


def _initialize_cached_climate_if_present():
    """Let your existing nextAvgWindSpeed() use cached climate data.

    nextAvgWindSpeed uses functions.climateData on a zero-probability row.
    This reads a cache only if one exists; it doesn't access the internet or
    create sample climate data.
    """
    if getattr(project_functions, "climateData", None) is not None:
        return
    cached = Path("markov_chains/cached_climate_data.csv")
    if cached.is_file():
        import pandas as pd
        project_functions.climateData = pd.read_csv(cached, skiprows=1)


def simulate_air_pollution(
    steps=30, county_code="125", side_miles=0.3,
    initial_wind_direction="E", initial_wind_speed=5.0,
    use_markov_wind=True, use_markov_wind_speed=True,
    wind_direction_is_from=True,
    eddy_diffusivity_km2_h=1.50,
    source_plume_sigma_km=1.00,
    daily_retention=0.90,
    emission_per_mw=1.0, type_emission_factors=None,
    operating_days=None, return_details=False,
):
    """Simulate daily weather and continuous hourly plume evolution.

    Each DAY uses 24 HOURLY transport + emission updates. The previous
    pollution advects u * 1 hour and Gaussian-spreads by sqrt(2K*1h), while
    an hour of fresh emissions is continuously added along its wind path.
    Both the length (u * t) and width (sqrt(2Kt)) grow with elapsed time.

    Every day after day 1 calls BOTH of your project functions:
        functions.nextWindDir(direction)
        functions.nextAvgWindSpeed(speed_km_h)

    operating_days = {"Plant name": (start_day, last_day_or_None)}.
    Plants must ALSO have dataset status "OP" to emit.

    Returns either history (list of 2D lists) or (history, info) for plotting.
    """
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if not 0 <= daily_retention <= 1:
        raise ValueError("daily_retention must be between 0 and 1")
    if eddy_diffusivity_km2_h < 0 or not np.isfinite(eddy_diffusivity_km2_h):
        raise ValueError("eddy_diffusivity_km2_h must be finite and >= 0")
    if source_plume_sigma_km < 0 or not np.isfinite(source_plume_sigma_km):
        raise ValueError("source_plume_sigma_km must be finite and >= 0")

    county = load_county(county_code, side_miles)
    shape = county["shape"]
    cell_km = county["cell_m"] / 1000.0
    plants = county["plants"]
    grid = np.zeros(shape, dtype=float)
    history = []
    winds = []
    speeds = []
    operating_days = {} if operating_days is None else operating_days
    wind = str(initial_wind_direction).upper().strip()
    speed = float(initial_wind_speed)
    _initialize_cached_climate_if_present()

    hourly_retention = daily_retention ** (1.0 / 24.0)
    hourly_sigma_cells = sqrt(2.0 * eddy_diffusivity_km2_h) / cell_km

    for day in range(1, steps + 1):
        if day > 1:
            if use_markov_wind:
                try:
                    wind = str(project_functions.nextWindDir(wind)).upper().strip()
                except (FileNotFoundError, KeyError) as exc:
                    raise RuntimeError(
                        "Wind-direction Markov chain unavailable: check "
                        "markov_chains/markov_chain_windDir.csv"
                    ) from exc
            if use_markov_wind_speed:
                try:
                    speed = float(project_functions.nextAvgWindSpeed(speed))
                except (FileNotFoundError, KeyError, TypeError, AttributeError) as exc:
                    raise RuntimeError(
                        "Wind-speed Markov chain unavailable or climateData "
                        "not initialized. Check markov_chains/markov_chain_wind.csv "
                        "and your cached climate data (or call "
                        "functions.initializeWeatherClimate() beforehand)."
                    ) from exc

        dr, dc = wind_displacement_cells(
            wind, speed, 1.0, cell_km, wind_direction_is_from,
        )
        active = []
        for plant in plants:
            start, end = operating_days.get(plant["name"], (1, None))
            if day >= start and (end is None or day <= end):
                active.append(plant)

        daily_emissions = make_emissions_grid(
            active, shape, emission_per_mw, type_emission_factors,
        )
        hourly_emissions = _continuous_hourly_emissions(
            daily_emissions, dr, dc, cell_km,
            source_plume_sigma_km, eddy_diffusivity_km2_h,
        )

        for _ in range(24):
            # Gaussian convolution solves horizontal diffusion over one hour.
            # Displacement by actual wind speed solves constant-wind advection.
            grid *= hourly_retention
            if hourly_sigma_cells > 0:
                grid = _gaussian_filter_zero(grid, sigma=hourly_sigma_cells)
            if abs(dr) > 1e-12 or abs(dc) > 1e-12:
                grid = _shift_bilinear_zero(grid, dr, dc)
            # An operating plant emits again EVERY hour, not only on day 1.
            grid += hourly_emissions

        history.append(grid.tolist())
        winds.append(wind)
        speeds.append(speed)

    if return_details:
        return history, {**county, "winds": winds, "speeds": speeds,
                         "eddy_diffusivity_km2_h": eddy_diffusivity_km2_h,
                         "source_plume_sigma_km": source_plume_sigma_km,
                         "wind_direction_is_from": wind_direction_is_from}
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
    fig.subplots_adjust(bottom=0.23, right=0.86)
    ax.set_facecolor("#24272d")

    image = ax.imshow(
        history[0], origin="lower", cmap="inferno", interpolation="nearest",
        norm=PowerNorm(gamma=0.4, vmin=0, vmax=max(peak, 1e-12)),
    )
    fig.colorbar(image, ax=ax, label="Relative air-pollution index")
    _draw_county_outline(
        ax, details["boundary"], details["left"],
        details["bottom"], details["cell_m"],
    )

    op_plants = [p for p in plants if str(p.get("status", "")).strip().upper() == "OP"]
    other_plants = [p for p in plants if str(p.get("status", "")).strip().upper() != "OP"]
    if other_plants:
        ax.scatter([p["col"] for p in other_plants],
                   [p["row"] for p in other_plants],
                   marker="x", s=55, color="cyan", linewidths=1.5, zorder=6,
                   label=f"Not marked operating ({len(other_plants)})")
    if op_plants:
        ax.scatter([p["col"] for p in op_plants],
                   [p["row"] for p in op_plants],
                   marker="o", s=70, facecolors="lime", edgecolors="black",
                   zorder=7, label=f"Marked OP ({len(op_plants)})")

    if show_plant_names:
        for p in plants:
            ax.annotate(str(p["name"]), (p["col"], p["row"]),
                        xytext=(5, 4), textcoords="offset points", fontsize=7)

    ax.legend(loc="upper right", fontsize=8)
    ax.set_xlim(-0.5, cols - 0.5)
    ax.set_ylim(-0.5, rows - 0.5)
    ax.set_aspect("equal")
    ax.set_xlabel("EnviroGrid column (west to east)")
    ax.set_ylabel("EnviroGrid row (south to north)")

    def update_title(day_index):
        current = np.asarray(history[day_index])
        current_peak = float(np.max(current))
        # The 1%-of-peak threshold is for DISPLAY only: not exposure risk.
        plume_area = float(np.count_nonzero(
            current >= 0.01 * current_peak
        )) * details["side_miles"] ** 2 if current_peak > 0 else 0.0
        wind = details["winds"][day_index]
        speed = details["speeds"][day_index]
        label = "from" if details["wind_direction_is_from"] else "toward"
        ax.set_title(
            f"Washington County Air Pollution — Day {day_index + 1}/{len(history)}\n"
            f"Wind {label} {wind}: {speed:.1f} km/h  |  "
            f"Plume footprint (>=1% peak): {plume_area:.1f} sq mi"
        )

    update_title(0)
    slider_ax = fig.add_axes([0.19, 0.09, 0.63, 0.035])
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
    history, details = simulate_air_pollution(
        steps=30,
        county_code="125",           # Washington County, PA
        side_miles=0.3,             # same resolution as the plant locator
        initial_wind_direction="E",  # meteorological FROM east
        initial_wind_speed=5.0,     # km/h
        use_markov_wind=True,       # your functions.nextWindDir()
        use_markov_wind_speed=True, # your functions.nextAvgWindSpeed()
        eddy_diffusivity_km2_h=1.50, # wider spread (was 0.25), illustrative
        source_plume_sigma_km=1.00,  # wider source plume (was 0.35), illustrative
        daily_retention=0.90,      # assumed daily survival (not calibrated)
        return_details=True,
    )
    print(f"Plants listed in this county: {len(details['plants'])}")
    print("Marked operating:", sum(
        str(p.get("status", "")).strip().upper() == "OP"
        for p in details["plants"]
    ))
    for p in details["plants"]:
        print(f"  {p['name']}: {p['status']} | type={p['type']} | "
              f"MW={p['capacity_mw']} | grid=({p['row']}, {p['col']})")
    show_step_graph(history, details)
