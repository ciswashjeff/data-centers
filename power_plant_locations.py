
"""
Find Pennsylvania power plants within a county and
locate their positions on the EnviroGrid.
"""

from math import floor, isfinite
import geopandas as gpd

from enviro_Grid_generator_from_census import read_county, MILE_IN_METERS


# Power plant shapefile
POWER_PLANTS = "Power_Plants/Power_Plants.shp"


def get_county_power_plants(
    county_code="003",
    side_miles=0.3,
    operating_only=True
):
    """
    Find power plants within a selected county.

    Parameters:
        county_code (str): County FIPS code.
        side_miles (float): Grid cell size in miles.
        operating_only (bool): Include only operating plants.

    Returns:
        list: Dictionaries containing power plant information,
              latitude, longitude, and grid position.
    """

    if side_miles <= 0:
        raise ValueError("Grid cell size must be positive")

    # Retrieve county boundaries from Census data
    blocks = read_county(str(county_code).zfill(3))
    boundary = blocks.geometry.union_all()

    # Read Pennsylvania power plant locations
    plants = gpd.read_file(POWER_PLANTS)

    # Match coordinate systems
    plants = plants.to_crs(blocks.crs)

    # Keep only plants within county boundaries
    plants = plants[
        plants.geometry.intersects(boundary)
    ].copy()

    # Optionally exclude retired or inactive plants
    if operating_only:
        plants = plants[
            plants["STATUS"] == "OP"
        ].copy()

    # Calculate grid origin
    side = side_miles * MILE_IN_METERS

    xmin, ymin, xmax, ymax = blocks.total_bounds

    left = floor(xmin / side) * side
    bottom = floor(ymin / side) * side

    # Store each plant's information
    results = []

    for _, plant in plants.iterrows():

        # Retrieve plant capacity
        capacity = float(plant["OPER_CAP"])

        if not isfinite(capacity) or capacity < 0:
            capacity = None

        # Determine the grid position
        row = floor(
            (plant.geometry.y - bottom) / side
        )

        col = floor(
            (plant.geometry.x - left) / side
        )

        results.append({
            "name": plant["NAME"],
            "type": plant["TYPE"],
            "status": plant["STATUS"],
            "latitude": float(plant["LATITUDE"]),
            "longitude": float(plant["LONGITUDE"]),
            "capacity_mw": capacity,
            "row": int(row),
            "col": int(col)
        })

    return results

if __name__ == "__main__":

    # Allegheny County
    plants = get_county_power_plants(
        county_code="003",
        side_miles=0.3
    )

    for plant in plants:
        print(plant)

    print(f"\nFound {len(plants)} operating power plants")

