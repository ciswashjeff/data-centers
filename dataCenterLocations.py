
"""
Find data center projects within a Pennsylvania county
and locate their positions on the EnviroGrid.
"""

from math import floor
import pandas as pd
import geopandas as gpd

from enviro_Grid_generator_from_census import read_county, MILE_IN_METERS


# Data center project CSV
DATA_CENTERS = "DataCenterProjectTrackingAllProjects.csv"


def add_data_centers(
    PG,
    county_code="125",
    side_miles=0.3,
    permit_status=None
):
    """
    Add data centers within a selected county to the power grid.

    Parameters:
        PG: Existing NetworkX power grid.
        county_code (str): County FIPS code.
        side_miles (float): Grid cell size in miles.
        permit_status (str): Permit status filter.

            Possible inputs:
                "Pending"
                "Complete"
                "UnsubmittedLocated"
                "UnsubmittedUnlocated"

            None = Include all permit statuses.

    Returns:
        PG: Updated power grid with data center nodes.
    """

    if side_miles <= 0:
        raise ValueError("Grid cell size must be positive")

    # Retrieve county boundaries from Census data.
    blocks = read_county(str(county_code).zfill(3))
    boundary = blocks.geometry.union_all()

    # Read data center project information.
    centers = pd.read_csv(DATA_CENTERS)

    # Optionally filter by permit status.
    if permit_status is not None:
        centers = centers[
            centers["PermitStatus"].str.strip().str.lower()
            == permit_status.strip().lower()
        ].copy()

    # Convert latitude and longitude into geographic points.
    centers = gpd.GeoDataFrame(
        centers,
        geometry=gpd.points_from_xy(
            centers["Longitude"],
            centers["Latitude"]
        ),
        crs="EPSG:4326"
    )

    # Match coordinate systems.
    centers = centers.to_crs(blocks.crs)

    # Keep only data centers within the selected county.
    centers = centers[
        centers.geometry.intersects(boundary)
    ].copy()

    # Calculate grid origin using the same method as power plants.
    side = side_miles * MILE_IN_METERS

    xmin, ymin, xmax, ymax = blocks.total_bounds

    left = floor(xmin / side) * side
    bottom = floor(ymin / side) * side

    # Add each data center to the power grid.
    for _, center in centers.iterrows():

        # Create a unique node name.
        node_name = f"DC_{int(center['ProjectID'])}"

        # Skip nodes that already exist.
        if node_name in PG:
            continue

        # Determine the grid position.
        row = floor(
            (center.geometry.y - bottom) / side
        )

        col = floor(
            (center.geometry.x - left) / side
        )

        # Add the data center node.
        PG.add_node(
            node_name,
            Name=center["ProjectName"],
            Latitude=float(center["Latitude"]),
            Longitude=float(center["Longitude"]),
            row=int(row),
            col=int(col)
        )

    return PG

