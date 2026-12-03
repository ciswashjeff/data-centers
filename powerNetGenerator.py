import networkx as nx
import pandas as pd
import numpy as np
import numexpr as ne
import powerPlantLocations as ppl
import functions as func
import random 
from scipy.ndimage import label
import enviro_Grid_generator_from_census as evg
import dataCenterLocations as dcl
state = func.loadInitialState("EnviroGrid samples/Washington County 125/suburban&urban/0_3_mile_A_minus1_flipped.csv")
PG = nx.DiGraph()

# CHANGED: all node ids in this file are now (col, row), and every row is an index into
# `state` (the flipped grid, row 0 = NORTH edge). The data sources below (power plants,
# substations, data centers) count rows from the SOUTH edge, so their rows are converted
# with gridRow(). Set a switch to False if that source's rows are already top-down.
# (Before this change residential nodes were (row, col) top-down while the others were
# (col, row) bottom-up, so addEdges measured distances between incompatible coordinates.)
PLANT_ROWS_FROM_SOUTH = True
SUBSTATION_ROWS_FROM_SOUTH = True
DATACENTER_ROWS_FROM_SOUTH = True

def gridRow(row, fromSouth, nRows=len(state)):
    """CHANGED: convert a row counted from the south edge into a row index of `state`."""
    return nRows - 1 - row if fromSouth else row



powerPlantLoc  = ppl.getCountyPowerPlants(operating_only=True)
powerPlantTypes = ["solar","wind","hydroelectric","nuclear","thermal","coal","gas"]

for x in powerPlantLoc:
    # CHANGED: row converted from south-up to the top-down row index of `state`
    PG.add_node((x['col'],gridRow(x['row'], PLANT_ROWS_FROM_SOUTH)),status="online",
    type=next((n for n in powerPlantTypes if n in x['type'].lower()), None))

powerPlantLoc = ppl.getCountyPowerPlants(operating_only=False)

for x in powerPlantLoc:
    # CHANGED: row converted from south-up to the top-down row index of `state`
    PG.add_node((x['col'],gridRow(x['row'], PLANT_ROWS_FROM_SOUTH)),status="online",
    type=next((n for n in powerPlantTypes if n in x['type'].lower()), None))



# Read Washington County using read_county from evg.py.
blocks = evg.read_county("125")

# Create the county information required by add_substations_to_grid.
side_miles = 0.3
cell_m = side_miles * evg.MILE_IN_METERS

from math import floor

xmin, ymin, xmax, ymax = blocks.total_bounds
left = floor(xmin / cell_m) * cell_m
bottom = floor(ymin / cell_m) * cell_m

# Obtain the grid dimensions using the existing make_grid function.
cells, rows, cols = evg.make_grid(blocks, side_miles)

county = {
    "left": left,
    "bottom": bottom,
    "cell_m": cell_m,
    "shape": (rows, cols),
    "crs": blocks.crs
}

# CHANGED: the row conversions above assume this grid and `state` have the same size.
if (rows, cols) != (len(state), len(state[0])):
    print(f"WARNING: make_grid gives {rows} x {cols} cells but the EnviroGrid file is "
          f"{len(state)} x {len(state[0])}; node rows/columns will not line up with it.")

def addSubstationsToGrid(county, PG, csv_file="substations.csv", seed=42):
    """
    Read substations from a CSV file and add them to the power grid.

    Substations without voltage are skipped.
    Missing classifications are randomly assigned.
    Multiple voltage values are reduced to the largest voltage.
    """

    import pandas as pd
    import random
    from math import floor
    from pyproj import Transformer

    # Read the CSV file
    data = pd.read_csv(csv_file)

    # Check that the required columns exist
    required = ["@id", "@lat", "@lon", "substation", "voltage"]
    for column in required:
        if column not in data.columns:
            raise ValueError(f"Missing required CSV column: {column}")

    # Set up random classification assignment
    rng = random.Random(seed)

    # Convert geographic coordinates to the county's projected CRS
    transformer = Transformer.from_crs(
        "EPSG:4326",
        county["crs"],
        always_xy=True
    )

    added_nodes = []

    for _, item in data.iterrows():

        # Read and validate coordinates
        try:
            latitude = float(item["@lat"])
            longitude = float(item["@lon"])

            if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
                continue

        except (ValueError, TypeError):
            continue

        # Skip substations without voltage
        if pd.isna(item["voltage"]):
            continue

        # Keep only the largest voltage value
        try:
            voltage = max(
                int(v.strip())
                for v in str(item["voltage"]).split(";")
                if v.strip()
            )
        except (ValueError, TypeError):
            continue

        # Read the substation classification
        classification = item["substation"]

        if pd.isna(classification) or str(classification).strip() == "":
            classification = rng.choice(
                ["distribution", "transmission"]
            )
        else:
            classification = str(classification).strip().lower()

        # Convert coordinates to the projected grid coordinate system
        x, y = transformer.transform(longitude, latitude)

        # Determine the EnviroGrid row and column
        col = floor((x - county["left"]) / county["cell_m"])
        row = floor((y - county["bottom"]) / county["cell_m"])

        # Skip substations outside the grid
        rows, cols = county["shape"]

        if not (0 <= row < rows and 0 <= col < cols):
            continue

        # Use the same node ID format as the other grid nodes
        # CHANGED: `row` above is counted from the south edge of the county; convert it to
        # the top-down row index of `state` so it matches the residential nodes.
        node_id = (col, gridRow(row, SUBSTATION_ROWS_FROM_SOUTH, rows))

        # Determine the power grid node type
        if classification in ["transmission", "generation"]:
            node_type = "tsub"
        else:
            node_type = "dsub"

        # Add the substation to the graph
        PG.add_node(
            node_id,
            status="online",
            type=node_type,
            voltage=voltage
        )

        added_nodes.append(node_id)

    # Return the added substation nodes
    return added_nodes
    
  
# Add substations using the improved function from functions.py.
substationLoc = addSubstationsToGrid(
    county, PG, csv_file="substations.csv", seed=42
)
# add data center
nodesBeforeDataCenters = set(PG.nodes)   # CHANGED: remember existing nodes to find the new ones
PG = dcl.addDataCenters(
    PG,
    county_code="125",
    side_miles=0.3,
    permit_status=None
)
# CHANGED: assumed to use the same (col, row-from-south) ids as the plants and substations.
# Relabel only the nodes addDataCenters added so their rows are top-down like `state`.
# Set DATACENTER_ROWS_FROM_SOUTH = False if dataCenterLocations.py already does this.
PG = nx.relabel_nodes(
    PG,
    {n: (n[0], gridRow(n[1], DATACENTER_ROWS_FROM_SOUTH))
     for n in PG.nodes if n not in nodesBeforeDataCenters}
)
print(list(PG.nodes(data=True)))


nodes = [n for n in PG.nodes]


def findCluster(arr, row, col, include_diagonals=False):
 
    arr = np.asarray(arr)
 
    # 1. Create a boolean mask of all cells matching the target cell's value
 
    mask = (arr == arr[row, col])
 
    # 2. Define connectivity (4-way orthogonal vs. 8-way including diagonals)
 
    structure = np.ones((3, 3)) if include_diagonals else None
 
    # 3. Label all connected components in the mask
 
    labeled_array, _ = label(mask, structure=structure)
 
    # 4. Count how many cells share the exact label of our starting cell
 
    target_label = labeled_array[row, col]
 
    coords = np.argwhere(labeled_array == target_label).tolist()
 
    # CHANGED: np.argwhere returns [row, col] pairs, but every other node id in this
    # file (power plants, substations, data centers) is (col, row). Swap each pair so
    # the cluster coordinates, and therefore the residential node ids that
    # addResNodes picks from them, use the same (col, row) order.
    # The function inputs (row, col) are unchanged: they index the array arr.
    coords = [(c, r) for r, c in coords]
 
    return coords

def addResNodes(state, PG):
 
    doneCoords = []
 
    for row in range(len(state)):
 
        # CHANGED: loop over the real number of columns. It used len(state), the row count,
        # so on this non-square grid (125 x 133) the last 8 columns got no residential nodes.
        for col in range(len(state[0])):
 
            # CHANGED: doneCoords holds (col, row) tuples now (see findCluster), so the
            # membership test must use (col, row) too. With the old (row, col) test this
            # would never match and every cell of a cluster would get its own node.
            if (col, row) not in doneCoords and state[row][col] in [1,2]:
 
                clusterCoords = findCluster(state, row, col, include_diagonals=True)
 
                # CHANGED: labels were swapped. In the EnviroGrid 1 = suburban and 2 = urban
                # (the GUI legend and the CSV use the same coding).
                if state[row][col] == 1:
 
                    nodeType = 'suburban'
 
                else:
 
                    nodeType =  'urban'
 
                nodeID = random.choice(clusterCoords)
 
                PG.add_node(nodeID, type=nodeType, status='online', size=len(clusterCoords))
 
                doneCoords.extend(clusterCoords)
 
addResNodes(state, PG)

# CHANGED: self-check. Every residential node must sit on a grid cell of the same kind
# (1 = suburban, 2 = urban). Prints one line so you can tell this version of the generator
# produced the node list; a non-zero count means the labels and the grid disagree.
_resMismatch = [
    n for n, d in PG.nodes(data=True)
    if d['type'] in ['urban', 'suburban']
    and state[n[1]][n[0]] != (2 if d['type'] == 'urban' else 1)
]
print(f"Residential type check: {len(_resMismatch)} nodes disagree with the grid cell they sit on (expected 0)")

 
def addEdges(PG):
    edges = []
    for n in PG.nodes:
        neighborTypes = []
        if PG.nodes[n]['type'] in ['solar', 'hydroelectric', 'wind', 'thermal', 'nuclear', 'coal', 'gas']:
            neighborTypes = ['tsub']
        elif PG.nodes[n]['type'] == 'tsub':
            neighborTypes = ['tsub', 'dsub']
        elif PG.nodes[n]['type'] == 'dsub':
            neighborTypes = ['dsub', 'urban', 'suburban']
        if neighborTypes:
            potentialNeighbors = [n for n in PG.nodes if PG.nodes[n]['type'] in neighborTypes]
            if potentialNeighbors:
                if n in potentialNeighbors:
                    potentialNeighbors.remove(n)
                distances = {
                    x: (
                        (x[0] - n[0])**2 +
                        (x[1] - n[1])**2
                    )**0.5
                    for x in potentialNeighbors
                }
                closestNeighbor = min(distances, key=distances.get)
                edges.append((n, closestNeighbor))
    PG.add_edges_from(edges)

    # CHANGED: connect every residential node to the grid. The loop above only gives each
    # distribution substation ONE edge (to its single closest neighbour) and residential
    # nodes never create edges themselves, so with D dsubs at most D of the urban/suburban
    # nodes were connected. All the others were isolated: they got no power, and the GUI
    # (which loads the graph from the edge list) never showed them.
    # Every residential node that is still unconnected now gets an edge from its nearest
    # distribution substation, in the same direction as the other edges (supplier -> consumer).
    dsubs = [n for n in PG.nodes if PG.nodes[n]['type'] == 'dsub']
    if dsubs:
        for n in list(PG.nodes):
            if PG.nodes[n]['type'] in ['urban', 'suburban'] and PG.degree(n) == 0:
                nearestDsub = min(
                    dsubs,
                    key=lambda d: (d[0] - n[0])**2 + (d[1] - n[1])**2
                )
                PG.add_edge(nearestDsub, n)
    else:
        print("WARNING: no distribution substations (dsub); residential nodes stay unconnected.")

    # CHANGED: report nodes that still have no edge, per type, so gaps are visible when generating.
    isolated = {}
    for n, attributes in PG.nodes(data=True):
        if PG.degree(n) == 0:
            isolated[attributes['type']] = isolated.get(attributes['type'], 0) + 1
    print("Nodes without any edge, by type:", isolated if isolated else "none")

addEdges(PG)
#print(powerPlantLoc)

# Save all nodes and their attributes to a CSV file
node_data = [
    {"id": node, **attributes}
    for node, attributes in PG.nodes(data=True)
]

pd.DataFrame(node_data).to_csv("generated_nodelist.csv", index=False)

# Save all edges to a CSV file
edge_data = [
    {"source": source, "target": target}
    for source, target in PG.edges()
]

pd.DataFrame(edge_data).to_csv("generated_edgelist.csv", index=False)

# Print confirmation
print("Power grid CSV files created successfully.")

print("\n--- NODE ATTRIBUTE TYPES ---")

for node, attributes in PG.nodes(data=True):
    print(f"\nNode: {node}")
    for attribute, value in attributes.items():
        print(f"  {attribute}: {type(value).__name__} = {value}")

import matplotlib.pyplot as plt

def visualize_power_grid(PG):

    # Assign colors based on node type
    node_colors = {
        "gas": "red",
        "coal": "black",
        "solar": "gold",
        "wind": "lightblue",
        "hydroelectric": "blue",
        "nuclear": "purple",
        "thermal": "orange",
        "substation": "green",
        "datacenter": "magenta",
        "tsub": "gray",
        "dsub": "lime"
    }

    # Get colors for each node
    colors = [
        node_colors.get(attributes.get("type", "unknown"), "gray")
        for node, attributes in PG.nodes(data=True)
    ]

    # Draw graph
    plt.figure(figsize=(14, 10))

    pos = {node: node for node in PG.nodes()}
    # CHANGED: rows are top-down (row 0 = north) now, so flip the y axis to draw north at the top.
    plt.gca().invert_yaxis()

    nx.draw_networkx(
        PG,
        pos=pos,
        node_color=colors,
        node_size=80,
        with_labels=False,
        edge_color="gray",
        alpha=0.8
    )

    # Create legend
    for node_type, color in node_colors.items():
        if any(
            attributes.get("type") == node_type
            for _, attributes in PG.nodes(data=True)
        ):
            plt.scatter([], [], color=color, label=node_type)

    plt.legend(title="Node Types")
    plt.title("Washington County Power Grid")
    plt.axis("off")
    plt.show()


visualize_power_grid(PG)
