"""
waterPollutionSim.py - water contaminant spread from power stations, substations
and data centers on the Washington County grid. See ASSUMPTIONS.md.

Main entry point (all that main.py needs):
    waterHeatMaps = runWaterPollutionSim(PG, powerInfo, steps)

  PG         networkx power grid; node ids are (col, row) tuples (or their string form,
             e.g. "(12, 34)") on the county grid and each node has a "Type" attribute
             (CHANGED: was documented as (row, column); ids are (col, row) everywhere now)
  powerInfo  dict-like: node -> power in MW (as from func.calculateNodePower)
  steps      number of days

Returns a list of `steps` 2D arrays (same shape as the county grid) of
concentration in mg/L at the end of each day. Water cells hold concentration,
land NaN, outside county -1.

How it works: every cell of the supplied grid is checked for water (USGS
National Hydrography Dataset streams, lakes and rivers). Pollution is only
present in water cells and spreads between neighbouring water cells.

Everything is read from / written to the folder containing this file. The first
call creates waterway_mask.csv (needs internet and: rasterio shapely pyproj
geopandas pygris pynhd). Later calls reuse that file; delete it to rebuild.
"""
import ast   # CHANGED: parse node ids safely (replaces eval)
from pathlib import Path

import numpy as np
from scipy import sparse

FOLDER = Path(__file__).resolve().parent
GRID_FILE = "0_3_mile_A_minus1_flipped.csv"
WATER_FILE = "waterway_mask.csv"
# CONFIRM: map each PG node Type to a pollution source type ("power_station",
# "substation" or "data_center"). Node types not listed here are ignored.
# CHANGED: "tsub" and "dsub" (the transmission / distribution substation types written by
# powerNetGenerator.py) added as substations. The old "Substation" key matched none of them.
# Other plant types (gas, nuclear, ...) are still ignored here - add them if they should pollute water.
WATER_TYPE_MAP = {"Coal": "power_station", "Substation": "substation", "tsub": "substation",
                  "dsub": "substation", "DataCenter": "data_center"}

CELL_M = 1609.344 * 0.3                # 0.3 mile in metres
DAY = 86400                            # seconds
KG_PER_MWH = {"power_station": 1.5, "substation": 0.01, "data_center": 1.0}
DECAY_PER_DAY = 0.1                    # first-order loss
DISPERSION_M2S = 10.0                  # spreading rate between water cells, m2/s
CHANNEL_WIDTH_M = 5.0                  # assumed water width in every water cell
CHANNEL_DEPTH_M = 0.5                  # assumed water depth in every water cell
CRS = "EPSG:32617"                     # UTM 17N, metres
FORCE_ORIENT = None                    # None = pick the best flip/rotation; or a key of ORIENT, e.g. "as_is"
# north-up raster -> the grid's array orientation
ORIENT = {"as_is": lambda a: a, "flip_lr": lambda a: a[:, ::-1], "flip_ud": lambda a: a[::-1],
          "rot180": lambda a: a[::-1, ::-1], "transpose": lambda a: a.T,
          "transpose_flip_lr": lambda a: a.T[:, ::-1], "transpose_flip_ud": lambda a: a.T[::-1],
          "transpose_rot180": lambda a: a.T[::-1, ::-1]}
# neighbouring cells: (d_row, d_col, relative weight). Diagonals are farther apart.
NEIGHBOURS = [(0, 1, 1.0), (1, 0, 1.0), (1, 1, 2 ** -0.5), (1, -1, 2 ** -0.5)]


# ===========================================================================
# Entry points
# ===========================================================================
def runWaterPollutionSim(PG, powerInfo, steps, grid=None, gridFile=GRID_FILE, folder=FOLDER):
    """
    Read sources from the power grid, build the water mask if missing, simulate.
    grid  pass main.py's `state` here so the water maps always match the GUI grid.
          If None, gridFile is loaded from `folder` instead.
    """
    sources = sourcesFromPowerGrid(PG, powerInfo, WATER_TYPE_MAP)
    folder = Path(folder)
    if grid is None:
        grid = np.loadtxt(folder / gridFile, delimiter=",", dtype=int)
    grid = np.asarray(grid, dtype=float).astype(int)
    maskPath = folder / WATER_FILE
    if maskPath.exists():
        water = np.loadtxt(maskPath, delimiter=",").astype(bool)
        if water.shape != grid.shape:
            print(f"{WATER_FILE} has shape {water.shape} but the grid is {grid.shape} - rebuilding it")
            water = None
    else:
        water = None
    if water is None:
        print("Water mask not found - building it (needs internet)...")
        prepareWaterMask(grid, folder)
        water = np.loadtxt(maskPath, delimiter=",").astype(bool)
    return simulate(grid, sources, steps, water)


def _norm(name):
    """'Data Center', 'data_center', 'DataCenter' -> 'datacenter'."""
    return str(name).lower().replace(" ", "").replace("_", "").replace("-", "")


def _nodePower(powerInfo, node):
    """
    Power (MW, positive) of one node. Works with
      - a dict / Series: node -> MW
      - a DataFrame indexed by node, with 'supply' and/or 'demand' columns
        (what main.py's powerInfo['supply'] / powerInfo['demand'] implies)
    """
    if hasattr(powerInfo, "columns"):                      # pandas DataFrame
        if node not in powerInfo.index:
            return 0.0
        row = powerInfo.loc[node]
        vals = [row[c] for c in ("supply", "demand") if c in powerInfo.columns]
        if not vals:                                       # fall back to any numeric column
            vals = [v for v in np.atleast_1d(row.values) if np.isscalar(v)]
        vals = [abs(float(v)) for v in vals if v == v]     # drop NaN
        return max(vals, default=0.0)
    try:
        return abs(float(powerInfo[node]))
    except (KeyError, TypeError):
        return 0.0


def sourcesFromPowerGrid(PG, powerInfo, typeMap, typeAttr="Type"):
    """
    Turn a networkx power grid into the sources list.
    PG         graph whose node ids are (col, row) tuples or strings like "(12, 34)"
               (CHANGED: was (row, column))
    powerInfo  node -> MW (dict/Series) or a DataFrame indexed by node with
               'supply'/'demand' columns. Negative values are made positive.
    typeMap    PG node type -> "power_station" / "substation" / "data_center".
               Matching ignores case, spaces and underscores. Node types not in
               typeMap are ignored (houses, etc.)
    """
    lookup = {_norm(k): v for k, v in typeMap.items()}
    sources, unmatched = [], set()
    for node, data in PG.nodes(data=True):
        # CHANGED: the generated graph stores the type under lowercase "type", but this looked
        # only for "Type", so every node was None and no source was found (all-zero water maps).
        t = data.get(typeAttr, data.get("type"))
        kind = lookup.get(_norm(t))
        if kind is None:
            unmatched.add(t)
            continue
        mw = _nodePower(powerInfo, node)
        # CHANGED: node ids are (col, row), but `sources` stays (type, row, col, power) because
        # simulate() indexes the grid as grid[row, col]. Reading the id as (row, col) put sources
        # on the transposed cell or past the grid edge. ast.literal_eval replaces eval (same result
        # for "(12, 34)", no code execution) and also accepts real tuples.
        cell = ast.literal_eval(node) if isinstance(node, str) else node
        sources.append((kind, int(cell[1]), int(cell[0]), mw))

    print(f"[water] {len(sources)} pollution sources, total {sum(s[3] for s in sources):.1f} MW")
    for s in sources:
        print(f"[water]   {s[0]:13s} at (row {s[1]}, col {s[2]})  {s[3]:.2f} MW")   # CHANGED: label the order
    if unmatched:
        print(f"[water] node types ignored (not in WATER_TYPE_MAP): {sorted(map(str, unmatched))}")
    if not sources or all(s[3] == 0 for s in sources):
        print("[water] WARNING: no source has any power, so every water map will be all zeros. "
              "Check WATER_TYPE_MAP against the node types above and the format of powerInfo "
              f"(got {type(powerInfo).__name__}).")
    return sources


# ===========================================================================
# Simulation
# ===========================================================================
def simulate(grid, sources, steps, water):
    """
    grid     2D int array: -1 outside county, 0 rural, 1 suburban, 2 urban
    sources  list of (type, row, col, power_mw)
    steps    number of days
    water    2D bool array, True where the cell contains water
    """
    grid, water = np.asarray(grid), np.asarray(water, bool)
    H, W = grid.shape
    assert water.shape == grid.shape, "water mask must match the grid shape"
    assert not (water & (grid < 0)).any(), "water outside county"
    assert water.any(), "no water cells"

    # One entry per water cell
    cells = np.flatnonzero(water.ravel())
    n = len(cells)
    pos = np.full(H * W, -1)
    pos[cells] = np.arange(n)
    rows, cols = np.divmod(cells, W)

    # Spreading: water cells exchange pollution with neighbouring water cells.
    # rate between two neighbours = D / CELL_M^2 x weight (per second). Mass is conserved.
    i_list, j_list, k_list = [], [], []
    for dr, dc, weight in NEIGHBOURS:
        r2, c2 = rows + dr, cols + dc
        ok = (r2 >= 0) & (r2 < H) & (c2 >= 0) & (c2 < W)
        j = np.full(n, -1)
        j[ok] = pos[r2[ok] * W + c2[ok]]
        ok = j >= 0
        i_list.append(np.flatnonzero(ok))
        j_list.append(j[ok])
        k_list.append(np.full(ok.sum(), DISPERSION_M2S / CELL_M**2 * weight))
    i, j, k = np.concatenate(i_list), np.concatenate(j_list), np.concatenate(k_list)
    K = sparse.coo_matrix((k, (i, j)), shape=(n, n))
    K = (K + K.T).tocsr()
    lap = (sparse.diags(np.asarray(K.sum(axis=1)).ravel()) - K).tocsr() * DAY   # per day

    # Daily load (kg/day) at each source's nearest water cell
    from scipy import ndimage
    _, (ri, ci) = ndimage.distance_transform_edt(~water, return_indices=True)
    load = np.zeros(n)
    for kind, row, col, mw in sources:
        if not (0 <= row < H and 0 <= col < W and grid[row, col] >= 0):
            print(f"[water] skipping source at (row {row}, col {col}): outside the county grid")   # CHANGED: label the order
            continue
        load[pos[ri[row, col] * W + ci[row, col]]] += mw * 24 * KG_PER_MWH[kind]

    # Sub-steps keep the explicit spreading stable
    nsub = int(np.ceil(lap.diagonal().max() / 0.5)) + 1
    decay = np.exp(-DECAY_PER_DAY / nsub)
    volume = CELL_M * CHANNEL_WIDTH_M * CHANNEL_DEPTH_M      # m3 of water per cell

    mass, results = np.zeros(n), []
    for _ in range(steps):
        for _ in range(nsub):
            mass += load / nsub
            mass -= (lap @ mass) / nsub
            mass *= decay
        # Land cells are NaN (not 0) so the GUI greys them out and only the
        # waterways are coloured; outside the county stays -1 (also greyed).
        out = np.full(grid.shape, np.nan)
        out[grid < 0] = -1
        out.ravel()[cells] = mass * 1000 / volume              # kg/m3 -> mg/L
        results.append(out)
    return results


# ===========================================================================
# Water mask (runs once; the download steps need internet)
#   1. download the Washington County, PA boundary (Census, via pygris)
#   2. stretch the county's bounding box edge to edge over the grid (the county
#      touches every grid edge) and pick the flip/rotation that best matches the
#      grid's -1 outline (or set FORCE_ORIENT). The grid is never rejected.
#   3. download USGS NHD streams, lakes and rivers (via pynhd)
#   4. mark every grid cell that any of them touches as water
# ===========================================================================
def prepareWaterMask(grid, folder=FOLDER):
    import pygris
    folder = Path(folder)
    counties = pygris.counties(state="PA", cb=True, year=2022, cache=True)
    county_gdf = counties[counties["GEOID"] == "42125"]
    county = county_gdf.to_crs(CRS).geometry.union_all()

    place = placeOnGrid(county, grid)
    print(f"Grid placement: {place['orient']} (information only, nothing is rejected), "
          f"cells are {place['cell_mi'][0]:.2f} x {place['cell_mi'][1]:.2f} miles (rows x cols)")

    water = waterMaskFromShapes(downloadWaterShapes(county_gdf), place, grid)
    np.savetxt(folder / WATER_FILE, water.astype(int), delimiter=",", fmt="%d")
    print(f"Saved {WATER_FILE} ({water.sum()} of {(grid >= 0).sum()} county cells contain water)")


def placeOnGrid(county, grid):
    """
    Stretch the county's bounding box (metres) over the grid and choose the best
    of 8 flips/rotations. -> dict(orient, iou, shape, transform, cell_mi)
    cell_mi = (cell size along rows, cell size along columns) in miles.
    """
    from rasterio import features
    from rasterio.transform import Affine
    H, W = grid.shape
    minx, miny, maxx, maxy = county.bounds
    best = {"iou": -1}
    for name, orient in ORIENT.items():
        if FORCE_ORIENT and name != FORCE_ORIENT:
            continue
        h, w = (W, H) if name.startswith("transpose") else (H, W)
        tf = Affine((maxx - minx) / w, 0, minx, 0, -(maxy - miny) / h, maxy)
        m = orient(features.rasterize([(county, 1)], (h, w), transform=tf, dtype="uint8")).astype(bool)
        iou = (m & (grid >= 0)).sum() / (m | (grid >= 0)).sum()
        if iou > best["iou"]:
            cy, cx = (maxy - miny) / h, (maxx - minx) / w          # north-up cell height / width
            cell_m = (cx, cy) if name.startswith("transpose") else (cy, cx)
            best = dict(iou=iou, orient=name, shape=(h, w), transform=tf,
                        cell_mi=(cell_m[0] / 1609.344, cell_m[1] / 1609.344))
    return best


def downloadWaterShapes(county_gdf):
    """USGS NHD flowlines, lakes/ponds and river polygons inside the county box (metres)."""
    import pynhd
    bbox = tuple(county_gdf.to_crs("EPSG:4326").total_bounds)
    shapes = []
    for layer in ("nhdflowline_network", "nhdwaterbody", "nhdarea"):
        gdf = pynhd.WaterData(layer).bybox(bbox).to_crs(CRS)
        shapes += [g for g in gdf.geometry if g is not None and not g.is_empty]
        print(f"  {layer}: {len(gdf)} features")
    if not shapes:
        raise RuntimeError("No water features were downloaded")
    return shapes


def waterMaskFromShapes(shapes, place, grid):
    """True where a grid cell is touched by any water shape (and is inside the county)."""
    from rasterio import features
    raster = features.rasterize([(s, 1) for s in shapes], place["shape"],
                                transform=place["transform"], all_touched=True, dtype="uint8")
    water = ORIENT[place["orient"]](raster).astype(bool) & (grid >= 0)
    assert water.shape == grid.shape
    return water
