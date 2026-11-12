'''
Purpose of this file
Generate 2020 Census County EnviroGrids

Data sources / methodology
 US Census, 2020 TIGER/Line Census Blocks:
  https://www.census.gov/geographies/mapping-files/time-series/geo/tiger-line-file.2020.html
  US Census, 2020 Urban / Rural criteria:
  https://www.census.gov/programs-surveys/geography/guidance/geo-areas/urban-rural.html
  US Census, 2020 TIGER/Line technical documentation:
  https://www2.census.gov/geo/pdfs/maps-data/data/tiger/tgrshp2020/TGRSHP2020_TechDoc_F-R.pdf

Shapefile components in PA County Census:
.shp = blocks polygons and coordinates
.shx = index of the shapes in .shp
.dbf = attributes (POP20, ALAND20, UR20, COUNTYFP20, etc.)
.prj = coordinate reference system
.cpg = text encoding for attributes
.xml = documentation/metadata

Output in "EnviroGrid samples/<County> County <code>/":
  original_census_density.png  : map of ORIGINAL Census-block density
  urban/                       : official 2020 Census urban/rural classes
  suburban&urban/              : experimental 3-class density thresholds

Each classification folder contains two sizes of csv grid, each in two forms:

A_minus1 : -1 = outside county; inside values start at 0
B_zero   : outside county is also 0, so the boundary distinction is lost

These integer grids can be read by the existing
BaseSim.py loadInitialState(filename) function without extra processing.

SOME IMPORTANT NOTES REGARDING THE CENSUS DATA:
  The Census field UR20 distinguishes urban from rural; it does not have an
  official suburban category. Census urban areas are delineated using housing
  density and connected geography, not our population cutoffs. We use UR20
  as supplied for the official model, and test a separate approximate model:
     0 = rural-like     : density < 500 people per square mile
     1 = suburban-like  : 500 <= density < 2500
     2 = urban-like     : density >= 2500
  
  Also Low-density space may also be farmland or industrial land, not necessarily nature.

  Grid size notes:
    A 1-mile cell covers 1 square mile. It can average together an urban core
    and its lower-density surroundings. A 0.5-mile side covers 0.25 square mi;
    a 0.3-mile side covers 0.09 square mi. Finer cells retain more geographic
    detail but require more computation.
'''
from math import floor, ceil #determining the bounding grid dimensions
from os import makedirs      # output folders 

import geopandas as gpd      # Read local census shapefiles; geographic overlays.
import matplotlib.pyplot as plt # Original population density maps.
import numpy as np          #Density work, integer grids, csv export.
from shapely.geometry import box  # Geometric operations for grid creation.

MILE_IN_METERS = 1609.344
SQ_M_PER_SQ_MILE = MILE_IN_METERS ** 2
PROJECTED_CRS = "EPSG:5070" # Equal area projection, meters, for area calculations and grid creation.
SHAPEFILE = "PA County Census/tl_2020_42_tabblock20.shp" # Local shapefile of 2020 Census blocks for Pennsylvania counties.
OUTPUT_FOLDER = "EnviroGrid samples" # Output folder for generated grids and maps.

# County names are not available in the block file's short FIPS attributes.
# This lookup is only for readable output folder names.
COUNTY_NAMES = {
    "001": "Adams", "003": "Allegheny", "005": "Armstrong", "007": "Beaver",
    "009": "Bedford", "011": "Berks", "013": "Blair", "015": "Bradford",
    "017": "Bucks", "019": "Butler", "021": "Cambria", "023": "Cameron",
    "025": "Carbon", "027": "Centre", "029": "Chester", "031": "Clarion",
    "033": "Clearfield", "035": "Clinton", "037": "Columbia", "039": "Crawford",
    "041": "Cumberland", "043": "Dauphin", "045": "Delaware", "047": "Elk",
    "049": "Erie", "051": "Fayette", "053": "Forest", "055": "Franklin",
    "057": "Fulton", "059": "Greene", "061": "Huntingdon", "063": "Indiana",
    "065": "Jefferson", "067": "Juniata", "069": "Lackawanna", "071": "Lancaster",
    "073": "Lawrence", "075": "Lebanon", "077": "Lehigh", "079": "Luzerne",
    "081": "Lycoming", "083": "McKean", "085": "Mercer", "087": "Mifflin",
    "089": "Monroe", "091": "Montgomery", "093": "Montour", "095": "Northampton",
    "097": "Northumberland", "099": "Perry", "101": "Philadelphia", "103": "Pike",
    "105": "Potter", "107": "Schuylkill", "109": "Snyder", "111": "Somerset",
    "113": "Sullivan", "115": "Susquehanna", "117": "Tioga", "119": "Union",
    "121": "Venango", "123": "Warren", "125": "Washington", "127": "Wayne",
    "129": "Westmoreland", "131": "Wyoming", "133": "York"
}

def read_county(code):
    """Read only the chosen county's Census blocks from the existing files."""

    # GeoPandas uses the .shp and automatically reads the matching .shx, .dbf,
    # and .prj in the same folder. We do not open those files separately.
    blocks = gpd.read_file(
        SHAPEFILE,
        where="COUNTYFP20 = '" + code + "'"
    )
    if blocks.empty:
        raise ValueError("County code not found in the Census file: " + code)

    # Latitude/longitude coordinates cannot be used directly to draw squares
    # with a known length in miles. EPSG:5070 measures area in square meters.
    blocks = blocks.to_crs(PROJECTED_CRS)
    blocks["POP20"] = blocks["POP20"].astype(float)
    blocks["ALAND20"] = blocks["ALAND20"].astype(float)

    # Census density = people / physical land area, converted to people/mi^2.
    # np.divide(..., where=...) prevents zero-land-area blocks from failing.
    land = blocks["ALAND20"].to_numpy()
    blocks["density"] = np.divide(
        blocks["POP20"].to_numpy() * SQ_M_PER_SQ_MILE,
        land,
        out=np.zeros(len(blocks)),
        where=land > 0
    )
    return blocks

def make_grid(blocks, side_miles):
    """Convert irregular Census blocks into square simulation cells."""

    side = side_miles * MILE_IN_METERS

    # Join all Census blocks to obtain the boundary of the selected county.
    boundary = blocks.geometry.union_all()
    xmin, ymin, xmax, ymax = blocks.total_bounds

    # Align the grid origin to a whole multiple of the side length.
    # The grid may be rectangular because county outlines are irregular.
    left = floor(xmin / side) * side
    bottom = floor(ymin / side) * side
    cols = ceil((xmax - left) / side)
    rows = ceil((ymax - bottom) / side)
    if rows * cols > 120000:
        raise ValueError("Too many grid cells; increase the square side length.")

    # Retain only square portions that actually overlap the county.
    # Positions outside remain -1 in the final rectangular numeric array.
    locations = []
    shapes = []
    for r in range(rows):
        for c in range(cols):
            x = left + c * side
            y = bottom + r * side
            square = box(x, y, x + side, y + side)
            if boundary.intersects(square):
                inside = boundary.intersection(square)
                if inside.area > 0:
                    locations.append((r, c))
                    shapes.append(inside)

    cells = gpd.GeoDataFrame(
        {
            "cell_id": list(range(len(shapes))),
            "row": [place[0] for place in locations],
            "col": [place[1] for place in locations]
        },
        geometry=shapes,
        crs=blocks.crs
    )

    # A new square can overlap many Census blocks. Overlay produces polygon
    # fragments, each indicating the portion of one block inside one cell.
    source = blocks[["POP20", "ALAND20", "UR20", "geometry"]].copy()
    source["block_area"] = source.geometry.area
    source = source[source["block_area"] > 0]
    fragments = gpd.overlay(
        cells[["cell_id", "geometry"]], source, how="intersection"
    )

    # An intersecting fragment receives the same fraction of a block's
    # population and Census land area as its fraction of the block's area.
    # This assumes population is uniform inside each original Census block.
    portion = fragments.geometry.area / fragments["block_area"]
    fragments["people"] = fragments["POP20"] * portion
    fragments["land"] = fragments["ALAND20"] * portion
    fragments["urban_land"] = np.where(
        fragments["UR20"] == "U", fragments["land"], 0
    )

    # Add up the contributions of every Census block overlapping each cell.
    totals = fragments.groupby("cell_id")[["people", "land", "urban_land"]].sum()
    for column in ("people", "land", "urban_land"):
        cells[column] = cells["cell_id"].map(totals[column]).fillna(0)

    land = cells["land"].to_numpy()
    cells["density"] = np.divide(
        cells["people"].to_numpy() * SQ_M_PER_SQ_MILE,
        land,
        out=np.zeros(len(cells)),
        where=land > 0
    )
    cells["urban_fraction"] = np.divide(
        cells["urban_land"].to_numpy(),
        land,
        out=np.zeros(len(cells)),
        where=land > 0
    )
    return cells, rows, cols

def make_array(cells, rows, cols, categories):
    """Put cell categories into the same 2D list shape used by Game of Life."""
    grid = np.full((rows, cols), -1, dtype=int)
    grid[cells["row"].to_numpy(), cells["col"].to_numpy()] = categories
    # Array row 0 is the southern edge; column 0 is the western edge.
    return grid

def save_pair(folder, label, array):
    """Export one classification using the two outside-county conventions."""

    # A_minus1 preserves the distinction between rural and outside territory.
    # B_zero changes every -1 to 0, so it is compatible with simpler models.
    # np.savetxt writes headerless comma-separated integers for BaseSim.py.
    np.savetxt(folder + "/" + label + "_A_minus1.csv",
               array, delimiter=",", fmt="%d")
    np.savetxt(folder + "/" + label + "_B_zero.csv",
               np.maximum(array, 0), delimiter=",", fmt="%d")

def save_density_map(blocks, filename, county_name, code):
    """Save the original block-density image, before the square-grid step."""
    fig, ax = plt.subplots(figsize=(9, 8))

    # Cap the DISPLAY colors at the 99th percentile. This is not a logarithm;
    # it does not alter population, density, or any values saved in the CSVs.
    color_cap = max(100.0, float(blocks["density"].quantile(0.99)))
    blocks.plot(
        column="density", ax=ax, cmap="inferno", legend=True,
        linewidth=0, vmin=0, vmax=color_cap,
        legend_kwds={"label": "People per square mile"}
    )
    ax.set_title(county_name + " County, PA (" + code + "): 2020 population density")
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(filename, dpi=170, bbox_inches="tight")
    plt.close(fig)

def generate_county(county_code="125", thresholds=(0, 500, 2500), fine_side_miles=0.3):
    """Create the county folders, density PNG, and eight integer CSV grids."""
    code = str(county_code).zfill(3)
    if len(code) != 3 or not code.isdigit():
        raise ValueError("County must have a three-digit Pennsylvania FIPS code.")
    if len(thresholds) != 3 or not (0 <= thresholds[0] < thresholds[1] < thresholds[2]):
        raise ValueError("Thresholds must be [0, suburban_min, urban_min].")
    if not 0 < fine_side_miles < 1:
        raise ValueError("Fine square side must be between 0 and 1 mile.")

    name = COUNTY_NAMES.get(code, "PA_" + code)
    folder = OUTPUT_FOLDER + "/" + name + " County " + code

    # Prepare the output directories. We keep path strings simple and use
    # only the standard-library makedirs helper to create missing folders.
    makedirs(folder + "/urban", exist_ok=True)
    makedirs(folder + "/suburban&urban", exist_ok=True)

    blocks = read_county(code)
    save_density_map(blocks, folder + "/original_census_density.png", name, code)

    for side_miles in (1.0, fine_side_miles):
        cells, rows, cols = make_grid(blocks, side_miles)
        label = format(side_miles, "g") + "_mile"

        # Official model: more than half of a cell's allocated land must be
        # Census-designated urban for the cell to receive the value 1.
        official_categories = (cells["urban_fraction"] > 0.5).astype(int).to_numpy()
        official_grid = make_array(cells, rows, cols, official_categories)
        save_pair(folder + "/urban", label, official_grid)

        # Experimental model: density thresholds are people per square mile.
        # They apply to density regardless of the selected square side length.
        density = cells["density"].to_numpy()
        custom_categories = np.select(
            [density >= thresholds[2], density >= thresholds[1]],
            [2, 1],
            default=0
        )
        custom_grid = make_array(cells, rows, cols, custom_categories)
        save_pair(folder + "/suburban&urban", label, custom_grid)

        print("Side:", side_miles, "miles | Array:", rows, "x", cols,
              "| County cells:", len(cells),
              "| Allocated residents:", round(cells["people"].sum()))

    print("Saved county PNG and CSV grids in:", folder)


if __name__ == "__main__":
    # Change these three parameters to choose a county or compare grid sizes.
    generate_county("125", thresholds=[0, 500, 2500], fine_side_miles=0.3)
