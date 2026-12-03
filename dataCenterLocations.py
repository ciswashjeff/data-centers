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


def addDataCenters(
    PG,
    county_code="125",
    side_miles=0.3,
    permit_status=None
):
    """
    Add data centers within a selected county to the power grid.
    """

    if side_miles <= 0:
        raise ValueError("Grid cell size must be positive")

    # Read county boundaries.
    blocks = read_county(str(county_code).zfill(3))
    boundary = blocks.geometry.union_all()

    # Read data center project information.
    centers = pd.read_csv(DATA_CENTERS)

    # Filter by permit status if requested.
    if permit_status is not None:
        centers = centers[
            centers["PermitStatus"].str.strip().str.lower()
            == permit_status.strip().lower()
        ].copy()

    # Convert coordinates into geographic points.
    centers = gpd.GeoDataFrame(
        centers,
        geometry=gpd.points_from_xy(
            centers["Longitude"],
            centers["Latitude"]
        ),
        crs="EPSG:4326"
    )

    # Match the county coordinate system.
    centers = centers.to_crs(blocks.crs)

    # Keep data centers inside the county.
    centers = centers[
        centers.geometry.intersects(boundary)
    ].copy()

    # Calculate the grid origin.
    side = side_miles * MILE_IN_METERS

    xmin, ymin, xmax, ymax = blocks.total_bounds

    left = floor(xmin / side) * side
    bottom = floor(ymin / side) * side

    # Add each data center to the power grid.
    for _, center in centers.iterrows():

        # Determine the grid position.
        row = floor(
            (center.geometry.y - bottom) / side
        )

        col = floor(
            (center.geometry.x - left) / side
        )

        # Use the same node ID format as the other grid nodes.
        node_id = (col, row)

        # Add the data center node.
        PG.add_node(
            node_id,
            type="datacenter",
            status="online",
            Name=center["ProjectName"],
            ProjectID=center["ProjectID"],
            Latitude=float(center["Latitude"]),
            Longitude=float(center["Longitude"]),
            row=int(row),
            col=int(col),
            PermitStatus=center["PermitStatus"]
        )

    return PG
