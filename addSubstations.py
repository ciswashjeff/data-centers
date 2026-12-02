import pandas as pd
import geopandas as gpd
import random
import networkx as nx
from shapely.geometry import Point


def add_substations_to_grid(county, PG, csv_file="substations.csv",
                            seed=None):
    """
    Load substations, determine their EnviroGrid positions,
    and add them directly to the NetworkX power grid (PG).

    Substations without a classification are randomly assigned
    distribution or transmission.

    Substations without voltage are skipped.

    Returns a list of added substation node IDs.
    """

    data = pd.read_csv(csv_file)
    rng = random.Random(seed)

    left = county["left"]
    bottom = county["bottom"]
    cell_m = county["cell_m"]
    rows, cols = county["shape"]

    county_crs = county["crs"]

    # Convert all coordinates to the county's projected CRS.
    points = gpd.GeoSeries(
        gpd.points_from_xy(data["@lon"], data["@lat"]),
        crs="EPSG:4326"
    ).to_crs(county_crs)

    added_nodes = []

    for i, (_, sub) in enumerate(data.iterrows()):

        # Skip substations without voltage.
        voltage = sub["voltage"]

        if pd.isna(voltage) or str(voltage).strip() == "":
            continue

        # Keep existing classifications.
        classification = sub["substation"]

        # Randomly classify missing values.
        if pd.isna(classification) or str(classification).strip() == "":
            classification = rng.choice([
                "distribution",
                "transmission"
            ])

        # Determine grid position.
        x, y = points.iloc[i].x, points.iloc[i].y

        col = floor((x - left) / cell_m)
        row = floor((y - bottom) / cell_m)

        # Skip locations outside the grid.
        if not (0 <= row < rows and 0 <= col < cols):
            continue

        # Unique node identifier.
        node_id = f"substation_{int(sub['@id'])}"

        # Add substation to NetworkX graph.
        PG.add_node(
            node_id,
            Type="substation",
            voltage=str(voltage),
            substation=str(classification),
            row=row,
            col=col
        )

        added_nodes.append(node_id)

    return added_nodes
