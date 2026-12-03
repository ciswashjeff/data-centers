"""
PyQt6 GUI for the EnviroGrid / PowerGrid simulation.

Layout (from the whiteboard sketch):
  - Left:  weather readout (top-left), grid + network overlay, legend strip,
           node-symbol key, step slider with play/pause.
  - Right: collapsible panel with air / heat / water tabs, "Show PowerNet"
           checkbox, two exportable graphs, and blank space for future use.

Everything data-related goes through SimulationModel, which wraps the objects
built in main.py (state, records, PG, attributeTable, ...). This file does NOT
load any data itself and does not import main.py; main.py calls gui.run(...)
after the simulation has finished (see runGUI() in main.py).
Until the air/heat/water heat map lists are filled, the heatmap
and the top graph show "No data yet".
"""

import ast
import csv
import itertools
import math
import os
import sys

import numpy as np
import pandas as pd
import networkx as nx

import matplotlib.patches   # CHANGED: circle for the wind compass
import matplotlib.patheffects as pe  # (no matplotlib.use(): we embed the Qt canvas directly, leaving main.py's pyplot backend alone)
from matplotlib import colormaps
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.colors import ListedColormap, LogNorm, Normalize, to_hex
from matplotlib.figure import Figure

from PyQt6.QtCore import Qt, QPointF, QRect, QTimer, QVariantAnimation
from PyQt6.QtGui import QColor, QLinearGradient, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QFileDialog, QHBoxLayout, QLabel, QMainWindow,
    QPushButton, QSizePolicy, QSlider, QToolButton, QVBoxLayout, QWidget,
)


# =============================================================================
# CONFIGURATION  (edit these in code; nothing here is adjustable in the GUI)
# =============================================================================

# --- weather / temperature readout (top-left). Change these in code. ---
# The temperature comes from main.py (testTemp); the condition is the weather
# state recorded at each step (currState).
TEMPERATURE_UNIT = "°C"      # CONFIRM: unit of testTemp in main.py
WIND_MPH = None              # set a number to show wind in the readout (None hides it)
# CHANGED: added "Raining", "Snowing" and "Hail" (the states functions.nextWeatherState returns)
WEATHER_ICONS = {"Clear": "☀", "Cloudy": "☁", "Rain": "🌧", "Raining": "🌧", "Storm": "⛈",
                 "Snowing": "❄", "Hail": "🧊"}  # unknown states get no icon

# --- simulation ---
PLAY_INTERVAL_MS = 200       # animation speed
VARIABLES = ("air", "heat", "water")

# Aggregate used for the "aggregate of all squares" graph (np.nansum, np.nanmean, ...)
AGGREGATE_FUNC = np.nansum

# --- base grid colors: colorblind-safe triad (Okabe-Ito) ---
CELL_LABELS = {0: "Nature", 1: "Suburban", 2: "Urban"}
CELL_COLORS = {0: "#A8C9A0", 1: "#E8C878", 2: "#8DB8D8"}
NO_DATA_COLOR = "#E6E6E6"    # value -1 (and missing heatmap data)

# --- one colorblind-safe sequential colormap per tab ---
HEATMAP_CMAPS = {"air": "cividis", "heat": "inferno", "water": "YlGnBu"}
# Tabs drawn on a log colour scale (values spanning many orders of magnitude).
# LOG_DECADES = how many powers of ten below the maximum are still coloured.
HEATMAP_LOG = {"water": True, "heat": True}   # CHANGED: heat added
LOG_DECADES = 6

# --- network styling ---
NODE_TYPE_ATTRS = ("type", "Type")   # CHANGED: node attribute names tried in order (powerNetGenerator.py writes "type")

# CHANGED: powerNetGenerator.py now writes EVERY node id as (col, row) with the row being the
# top-down index into the flipped EnviroGrid, so no per-type conversion is needed
# (ARRAY_INDEX_TYPES = None). Regenerate generated_nodelist.csv / generated_edgelist.csv with the
# new generator first. For files made by the OLD generator use
#   ARRAY_INDEX_TYPES = {"urban", "suburban"}  (their rows are top-down; all other types are
#   (col, row) with the row counted from the south and are flipped when GENERATOR_ROWS_FROM_SOUTH)
#   and ID_ORDER = "col_row" for residential ids made after the findCluster fix, "row_col" before it.
ARRAY_INDEX_TYPES = None
GENERATOR_ROWS_FROM_SOUTH = True            # only used when ARRAY_INDEX_TYPES is a set
ID_ORDER = "col_row"                        # ids are (col, row); "row_col" only for very old files
EDGE_TYPE_ATTRS = ("edgeType", "Type", "type")   # edge attribute names tried in order (CONFIRM)
# Marker per node type. Optionally read it from a column of attributeTable instead:
NODE_MARKER_COLUMN = None        # e.g. "marker" if attributeTable has such a column
# CHANGED: one UNIQUE marker per node type (previously 4 shapes were cycled over 12 types, so e.g.
# datacenter and suburban were both squares). Supported markers: o s ^ v < > D d p h 8 * P X
NODE_MARKERS = {
    "coal": "o", "gas": "o", "nuclear": "o", "solar": "o", "wind": "o",
    "hydroelectric": "o", "thermal": "o",
    "tsub": "^", "dsub": "^", "datacenter": "X",
    "urban": "d", "suburban": "d",   # CHANGED: suburban was "<" (a triangle); "d" = thin diamond, used by no other type
}
# CHANGED: shapes handed out, in order, to any type not listed above (never a shape already in use)
AUTO_MARKERS = ["o", "s", "^", "v", "<", ">", "D", "d", "p", "h", "8", "*", "P", "X"]
# Power plant types get their own color (type -> color). Everything else is DEFAULT.
POWER_PLANT_COLORS = {           # CHANGED: Okabe-Ito colours for the types powerNetGenerator.py creates
    "coal": "#000000", "gas": "#D55E00", "nuclear": "#CC79A7", "solar": "#F0E442",
    "wind": "#56B4E9", "hydroelectric": "#0072B2", "thermal": "#E69F00",
}
# CHANGED: tsub and dsub are both triangles, so they get clearly different colours (dark vs light purple/pink)
SUBSTATION_COLORS = {"tsub": "#FF6F61", "dsub": "#008080"}
# Suburban and Urban colors
AREA_COLORS = {"suburban": "#6A3D9A", "urban": "#D63384"}
DEFAULT_NODE_COLOR = "#EAC435"
EDGE_STYLES = {                  # edge type -> (label, linewidth, linestyle)  (CONFIRM meanings)
    "ehv": ("ehv", 3.0, "-"),
    "hv": ("hv", 2.0, "-"),
    "p": ("p", 1.2, "--"),
}

GRAPH_COLORS = {"top": "#0072B2", "bottom": "#D55E00"}
# CHANGED: y-axis units of the line charts (the top chart sums each heat map over all cells)
GRAPH_UNITS = {"air": "tonnes CO₂", "heat": "°C, summed over cells",
               "water": "mg/L, summed over cells"}
POWER_UNIT = "W"

# CHANGED: 16-point compass, angle in degrees clockwise from north (direction the wind comes FROM)
COMPASS_POINTS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
                  "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
PANEL_WIDTH = 400


# =============================================================================
# DATA MODEL  (mirrors main.py's structures)
# =============================================================================

class SimulationModel:
    """
    Wraps the objects main.py builds, plus accessors for the GUI. Lists and
    dicts are referenced, not copied, so data appended later stays visible
    (call window.reload_data() afterwards).

    Heat map contract (CHANGED: replaces the old per-cell `records` dict):
        airHeatMaps, heatHeatMaps, waterHeatMaps -> one list each; entry [step]
        is a 2D array (rows x cols, same shape as `state`) of values at that step.
    supply_history[step]  -> total energy supply at that step
    weather_history[step] -> weather state string at that step
    """

    def __init__(self, state, airHeatMaps, heatHeatMaps, waterHeatMaps, PG,
                 attributeTable, edgeAttributeTable,
                 supplyHistory, weatherHistory, temperature,
                 tempHistory=None, windDirHistory=None,   # CHANGED: per-day temperature and wind
                 statusHistory=None):                     # CHANGED: per-day node statuses
        self.state = state
        self.size = len(state)
        self.state_array = np.array(state, dtype=float)
        self.rows, self.cols = self.state_array.shape   # CHANGED: grid may be non-square

        # CHANGED: heat maps come from three lists of 2D arrays, keyed by tab name
        self.heat_maps = {"air": airHeatMaps, "heat": heatHeatMaps, "water": waterHeatMaps}
        self.supply_history = supplyHistory
        self.weather_history = weatherHistory
        self.temperature = temperature
        self.temp_history = tempHistory or []          # CHANGED: temperature for each day
        self.wind_dir_history = windDirHistory or []   # CHANGED: 24 hourly wind directions per day
        self.status_history = statusHistory or []      # CHANGED: {node: status} for each day

        self.PG = PG
        self.attributeTable = attributeTable
        self.edgeAttributeTable = edgeAttributeTable

        self._agg_cache = {}
        self._range_cache = {}
        self.node_styles = self._build_node_styles()
        self.node_pos = {n: node_xy(n, d, self.rows) for n, d in PG.nodes(data=True)}   # CHANGED
        self.report_node_positions()
        self.check_residential_types()   # CHANGED

    def temperature_at(self, step):
        """CHANGED: that day's temperature from tempHistory (falls back to the single value)."""
        if step < len(self.temp_history):
            return self.temp_history[step]
        return self.temperature

    def status_at(self, node, step):
        """CHANGED: a node's status on that day from statusHistory; falls back to the node's
        current "status" attribute when no history was recorded."""
        if step < len(self.status_history) and node in self.status_history[step]:
            return self.status_history[step][node]
        return self.PG.nodes[node].get("status", "")

    def wind_to_deg(self, step):
        """CHANGED: average wind direction for the day, as the compass bearing the wind blows TO
        (degrees clockwise from north). The 24 hourly 'from' directions are averaged as unit
        vectors. Returns (bearing, name of the average 'from' direction), or (None, None) when
        there is no data or the directions cancel out."""
        if step >= len(self.wind_dir_history):
            return None, None
        x = y = 0.0
        for d in self.wind_dir_history[step]:
            if d in COMPASS_POINTS:
                a = math.radians(COMPASS_POINTS.index(d) * 22.5)
                x += math.sin(a)
                y += math.cos(a)
        if math.hypot(x, y) < 1e-9:
            return None, None
        from_deg = math.degrees(math.atan2(x, y)) % 360
        return (from_deg + 180) % 360, COMPASS_POINTS[int(round(from_deg / 22.5)) % 16]

    def weather_at(self, step):
        if step < len(self.weather_history):
            return self.weather_history[step]
        return None
        self._agg_cache = {}
        self._range_cache = {}

    # ---- steps ----
    @property
    def n_steps(self):
        observed = max((len(v) for v in self.heat_maps.values() if v is not None), default=0)  # CHANGED
        observed = max(observed, len(self.supply_history))
        return max(observed, 1)

    def invalidate_cache(self):
        """Call after the heat map lists / supply_history change."""
        self._agg_cache.clear()
        self._range_cache.clear()

    # ---- grid values ----
    def values_at(self, var, step):
        """rows x cols array of `var` at `step`; NaN where no data or state == -1."""
        out = np.full((self.rows, self.cols), np.nan)
        maps = self.heat_maps.get(var)
        if maps is not None and step < len(maps) and maps[step] is not None:  # CHANGED
            arr = np.asarray(maps[step], dtype=float)
            if arr.shape != out.shape:
                raise ValueError(f"{var} heat map at step {step} has shape {arr.shape}, "
                                 f"expected {out.shape} (same as the EnviroGrid)")
            out = np.where(self.state_array >= 0, arr, np.nan)
        return out

    def aggregate_series(self, var):
        """Aggregate over all (non -1) squares at every step."""
        if var not in self._agg_cache:
            series = []
            for step in range(self.n_steps):
                vals = self.values_at(var, step)
                series.append(AGGREGATE_FUNC(vals) if np.isfinite(vals).any() else np.nan)
            self._agg_cache[var] = np.array(series, dtype=float)
        return self._agg_cache[var]

    def value_range(self, var):
        """(min, max) of `var` across all steps, for a stable heatmap scale.
        For log-scaled tabs, min is the smallest positive value (floored at
        max / 10**LOG_DECADES)."""
        if var not in self._range_cache:
            log = HEATMAP_LOG.get(var, False)
            lo, hi = np.inf, -np.inf
            for step in range(self.n_steps):
                vals = self.values_at(var, step)
                if log:
                    vals = np.where(vals > 0, vals, np.nan)
                if np.isfinite(vals).any():
                    lo = min(lo, np.nanmin(vals))
                    hi = max(hi, np.nanmax(vals))
            if lo > hi:
                lo, hi = (0.1, 1.0) if log else (0.0, 1.0)
            if log:
                lo = max(lo, hi / 10 ** LOG_DECADES)
            self._range_cache[var] = (lo, hi)
        return self._range_cache[var]

    def norm(self, var):
        """Colour normalisation for a heatmap tab (log or linear)."""
        lo, hi = self.value_range(var)
        if HEATMAP_LOG.get(var, False):
            return LogNorm(vmin=lo, vmax=hi if hi > lo else lo * 10, clip=True)
        return Normalize(vmin=lo, vmax=hi if hi > lo else lo + 1)

    def supply_series(self):
        out = np.full(self.n_steps, np.nan)
        for i, v in enumerate(self.supply_history[: self.n_steps]):
            out[i] = v
        return out

    # ---- network ----
    def report_node_positions(self):
        """CHANGED: one-off console check of where each node type lands on the grid.
        Residential nodes should sit on cells with value 1/2 and the others inside the
        county (value >= 0). The last column shows the same count if the vertical
        convention were the other way round, to help pick GENERATOR_ROWS_FROM_SOUTH."""
        def cell_value(x, y):
            r, c = int(round(y)), int(round(x))
            return self.state_array[r, c] if 0 <= r < self.rows and 0 <= c < self.cols else -1
        by_type = {}
        for n, d in self.PG.nodes(data=True):
            by_type.setdefault(node_type_of(d), []).append((n, d))
        print("[network] node placement (inside county / total):")
        for t, items in sorted(by_type.items(), key=lambda kv: str(kv[0])):
            inside = sum(cell_value(*self.node_pos[n]) >= 0 for n, _ in items)
            line = f"  {str(t):14s} {inside:4d} / {len(items):<4d}"
            if ARRAY_INDEX_TYPES is not None and t not in ARRAY_INDEX_TYPES:
                alt = 0
                for n, d in items:
                    a, b = ast.literal_eval(n) if isinstance(n, str) else n
                    x, y = (a, b) if ID_ORDER == "col_row" else (b, a)
                    alt += cell_value(x, y if GENERATOR_ROWS_FROM_SOUTH else self.rows - 1 - y) >= 0
                line += f"   (other vertical convention: {alt})"
            print(line)

    def check_residential_types(self):
        """CHANGED: console check that every urban/suburban node sits on a grid cell of the same
        kind (EnviroGrid: 1 = suburban, 2 = urban). A mismatch means the node list does not match
        this grid (e.g. it was generated with swapped labels) rather than a drawing problem."""
        expected = {"suburban": 1, "urban": 2}
        bad = {"suburban": [], "urban": []}
        total = {"suburban": 0, "urban": 0}
        for n, d in self.PG.nodes(data=True):
            t = node_type_of(d)
            if t not in expected:
                continue
            x, y = self.node_pos[n]
            r, c = int(round(y)), int(round(x))
            value = self.state_array[r, c] if 0 <= r < self.rows and 0 <= c < self.cols else None
            total[t] += 1
            if value != expected[t]:
                bad[t].append((n, value))
        for t in expected:
            line = f"[network] {t}: {total[t] - len(bad[t])} of {total[t]} nodes sit on a {t} cell"
            if bad[t]:
                shown = ", ".join(f"{n} on value {v}" for n, v in bad[t][:5])
                line += f"  <-- {len(bad[t])} MISMATCH, e.g. {shown}"
            print(line)
        if bad["urban"] or bad["suburban"]:
            print("[network] Residential node types disagree with the grid. If almost every urban node is on "
                  "value 1 and every suburban node on value 2 the node list has swapped labels; regenerate it "
                  "with the current powerNetGenerator.py.")

    def _build_node_styles(self):
        """node type -> (marker, color)."""
        types = sorted(
            {node_type_of(d) for _, d in self.PG.nodes(data=True)}, key=str
        )
        # CHANGED: reserve the explicitly assigned shapes first so auto-assigned ones never repeat them
        used = {NODE_MARKERS[t] for t in types if t in NODE_MARKERS}
        free = [m for m in AUTO_MARKERS if m not in used]
        auto = itertools.chain(free, itertools.cycle(AUTO_MARKERS))   # cycle only if we run out
        styles = {}
        for t in types:
            marker = NODE_MARKERS.get(t)
            if (marker is None and NODE_MARKER_COLUMN
                    and t in self.attributeTable.index
                    and NODE_MARKER_COLUMN in self.attributeTable.columns):
                marker = self.attributeTable.loc[t, NODE_MARKER_COLUMN]
            if marker is None:
                marker = next(auto)
            styles[t] = (marker, POWER_PLANT_COLORS.get(t, SUBSTATION_COLORS.get(t, AREA_COLORS.get(t, DEFAULT_NODE_COLOR))))
            #styles[t] = (marker, POWER_PLANT_COLORS.get(t, SUBSTATION_COLORS.get(t, DEFAULT_NODE_COLOR)))
        return styles


# =============================================================================
# GRID VIEW
# =============================================================================

class GridView(FigureCanvas):
    def __init__(self, model):
        self.model = model
        fig = Figure(layout=None)
        super().__init__(fig)
        self.ax = fig.add_axes([0.01, 0.01, 0.98, 0.98])
        self.compass_ax = fig.add_axes([0.86, 0.79, 0.13, 0.20])   # CHANGED: wind compass, top-right corner
        self.wind = (None, None)                                    # CHANGED: (bearing to, name from)
        self.var = None          # None -> base grid, else "air"/"heat"/"water"
        self.step = 0
        self.show_network = True
        self.visible_node_types = set(model.node_styles)
        self.show_edges = True
        self.white_edges = False   # ADDED: "White Edges" toggle

        base = ListedColormap([CELL_COLORS[0], CELL_COLORS[1], CELL_COLORS[2]])
        base.set_bad(NO_DATA_COLOR)
        self.base_cmap = base
        self.redraw()

    def set_view(self, var, step, show_network, visible_node_types=None, show_edges=True,
                 wind=(None, None),   # CHANGED: wind = (bearing the wind blows to, name of 'from' direction)
                 white_edges=False):  # ADDED: draw edges in white instead of black
        self.var, self.step, self.show_network = var, step, show_network
        self.wind = wind
        self.white_edges = white_edges   # ADDED
        self.visible_node_types = (
            set(self.model.node_styles) if visible_node_types is None
            else set(visible_node_types)
        )
        self.show_edges = show_edges
        self.redraw()

    def heat_cmap(self, var):
        cmap = colormaps[HEATMAP_CMAPS[var]].copy()
        cmap.set_bad(NO_DATA_COLOR)
        return cmap

    def redraw(self):
        m, ax = self.model, self.ax
        ax.clear()

        rows, cols = m.rows, m.cols   # CHANGED: separate row / column counts
        x_edges = np.arange(-0.5, cols)   # cols + 1 cell boundaries
        y_edges = np.arange(-0.5, rows)   # rows + 1 cell boundaries
        # CHANGED: grid lines are now each cell's own border (black), drawn at sub-pixel
        # accuracy; the old ax.grid() lines were snapped to pixels and some vanished.
        mesh_kw = dict(edgecolors="black", linewidth=1.0, antialiased=True)

        if self.var is None:
            data = np.ma.masked_where(m.state_array < 0, m.state_array)
            ax.pcolormesh(x_edges, y_edges, data, cmap=self.base_cmap, vmin=0, vmax=2, **mesh_kw)
        else:
            vals = m.values_at(self.var, self.step)
            if HEATMAP_LOG.get(self.var, False):
                lo, _ = m.value_range(self.var)
                # water cells with ~no pollution get the lowest colour (not grey)
                vals = np.where(np.isfinite(vals), np.maximum(vals, lo), np.nan)
            data = np.ma.masked_invalid(vals)
            ax.pcolormesh(x_edges, y_edges, data, cmap=self.heat_cmap(self.var),
                          norm=m.norm(self.var), **mesh_kw)

        ax.set_xlim(-0.5, cols - 0.5)  # CHANGED
        ax.set_ylim(rows - 0.5, -0.5)  # row 0 at the top, matching the network overlay
        ax.set_aspect("equal")
        ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)

        if self.show_network:
            self._draw_network()
        self._draw_compass()   # CHANGED
        self.draw_idle()

    def _draw_compass(self):
        """CHANGED: compass in the top-right corner; the arrow points where the day's average
        wind blows TO (e.g. a wind from the north points south)."""
        cax = self.compass_ax
        cax.clear()
        cax.set_xlim(-1.5, 1.5)
        cax.set_ylim(-2.1, 1.5)
        cax.set_aspect("equal")
        cax.axis("off")
        cax.add_patch(matplotlib.patches.Circle((0, 0), 1.0, facecolor="white", edgecolor="black",
                                                linewidth=1.0, alpha=0.9))
        for label, (x, y) in {"N": (0, 1.3), "E": (1.3, 0), "S": (0, -1.3), "W": (-1.3, 0)}.items():
            cax.text(x, y, label, ha="center", va="center", fontsize=8, fontweight="bold")
        bearing, from_name = self.wind
        if bearing is None:
            cax.text(0, 0, "no\nwind data", ha="center", va="center", fontsize=6)
            return
        a = math.radians(bearing)
        dx, dy = 0.8 * math.sin(a), 0.8 * math.cos(a)
        cax.annotate("", xy=(dx, dy), xytext=(-dx, -dy),
                     arrowprops=dict(arrowstyle="-|>", color="black", linewidth=1.6, mutation_scale=12))
        cax.text(0, -1.9, f"wind from {from_name}", ha="center", va="center", fontsize=7)

    def _draw_network(self):
        """Node ids are (row, column) tuples -> plotted at x=column, y=row."""
        PG, ax = self.model.PG, self.ax
        # CHANGED: removed the white outline drawn around every edge

        pos = self.model.node_pos   # CHANGED: positions computed once, see node_xy()

        if self.show_edges:
            for u, v, d in PG.edges(data=True):
                if (node_type_of(PG.nodes[u]) not in self.visible_node_types
                        or node_type_of(PG.nodes[v]) not in self.visible_node_types):
                    continue
                _, lw, ls = EDGE_STYLES.get(edge_type_of(d), ("", 1.5, "-"))
                ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
                        color="white" if self.white_edges else "black",   # ADDED: edge colour toggle
                        linewidth=lw, linestyle=ls, zorder=2)

        by_type = {}
        for node, d in PG.nodes(data=True):
            node_type = node_type_of(d)
            if node_type in self.visible_node_types:
                by_type.setdefault(node_type, []).append(node)
        for t, nodes in by_type.items():
            marker, color = self.model.node_styles[t]
            # CHANGED: nodes whose status is "offline" on the selected day are drawn hollow
            # (outline only, in the node type's colour); online nodes keep the white outline.
            offline = [n for n in nodes
                       if str(self.model.status_at(n, self.step)).lower() == "offline"]
            online = [n for n in nodes if n not in offline]
            if online:
                ax.scatter([pos[n][0] for n in online], [pos[n][1] for n in online], marker=marker,
                           s=170, c=color, edgecolors="white", linewidths=1.2, zorder=3)
            if offline:
                ax.scatter([pos[n][0] for n in offline], [pos[n][1] for n in offline], marker=marker,
                           s=170, facecolors="none", edgecolors=color, linewidths=1.8, zorder=3)
        ax.set_xlim(-0.5, self.model.cols - 0.5)   # CHANGED
        ax.set_ylim(self.model.rows - 0.5, -0.5)   # CHANGED


# =============================================================================
# LEGEND WIDGETS
# =============================================================================

def node_type_of(data):
    """CHANGED: node type from a node's attribute dict (tries NODE_TYPE_ATTRS in order)."""
    for key in NODE_TYPE_ATTRS:
        if key in data:
            return data[key]
    return None


def node_xy(node, data, rows):
    """CHANGED: plot position (x, y) of a node = (grid column, grid row) of its cell.
    Handles the two id conventions described at ARRAY_INDEX_TYPES. Ids stored as
    text, e.g. "(12, 17)", are parsed too."""
    if isinstance(node, str):
        node = ast.literal_eval(node)
    a, b = float(node[0]), float(node[1])
    x, y = (a, b) if ID_ORDER == "col_row" else (b, a)          # x = column, y = row
    if ARRAY_INDEX_TYPES is None or node_type_of(data) in ARRAY_INDEX_TYPES:
        return (x, y)                                  # row already top-down
    return (x, rows - 1 - y if GENERATOR_ROWS_FROM_SOUTH else y)   # row counted from the south


def edge_type_of(data):
    """Edge type from an edge's attribute dict (tries EDGE_TYPE_ATTRS in order)."""
    for key in EDGE_TYPE_ATTRS:
        if key in data:
            return data[key]
    return None


def _qcolor(c):
    return QColor(to_hex(c))


class LegendWidget(QWidget):
    """Categorical swatches for the base grid, gradient bar for heatmaps."""

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(68)
        self.mode = "categories"
        self.cmap = None
        self.lo = self.hi = 0.0
        self.label = ""

    def set_categories(self):
        self.mode = "categories"
        self.update()

    def set_heatmap(self, cmap, lo, hi, label):
        self.mode, self.cmap, self.lo, self.hi, self.label = "heatmap", cmap, lo, hi, label
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(self.palette().text().color()))
        if self.mode == "categories":
            items = [(CELL_LABELS[k], CELL_COLORS[k]) for k in (0, 1, 2)]
            items.append(("No data (-1)", NO_DATA_COLOR))
            x = 6
            for text, color in items:
                p.fillRect(QRect(x, 14, 18, 18), _qcolor(color))
                p.drawText(QRect(x + 24, 12, 90, 22), Qt.AlignmentFlag.AlignVCenter, text)
                x += 120
        else:
            w = max(self.width() - 12, 10)
            grad = QLinearGradient(6, 0, 6 + w, 0)
            for i in range(17):
                r, g, b, _a = self.cmap(i / 16)
                grad.setColorAt(i / 16, QColor.fromRgbF(r, g, b))
            p.fillRect(QRect(6, 18, w, 14), grad)
            p.drawText(QRect(6, 0, w, 16), Qt.AlignmentFlag.AlignLeft, f"{self.label}  {self.lo:.3g}")
            p.drawText(QRect(6, 0, w, 16), Qt.AlignmentFlag.AlignRight, f"{self.hi:.3g}")
            p.drawText(QRect(6, 34, w, 12), Qt.AlignmentFlag.AlignLeft, "grey = no data")


class SymbolKeyWidget(QWidget):
    """Key for network node types (marker + color) and edge types."""

    def __init__(self, model):
        super().__init__()

        # Group node types by their marker symbol.
        grouped = {}
        for node_type, (marker, color) in model.node_styles.items():
            grouped.setdefault(marker, []).append(
                (str(node_type), marker, color)
            )

        # Store each marker group separately.
        self.node_groups = [
            sorted(group, key=lambda x: x[0])
            for marker, group in sorted(grouped.items())
        ]
        self._node_styles = dict(model.node_styles)

        self.edges = [
            (lbl, lw, ls)
            for (lbl, lw, ls) in EDGE_STYLES.values()
        ]
        self.visible_node_types = set(model.node_styles)
        self.on_toggle = None
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Click a node type to show or hide it")

        # Reserve enough height for each marker group.
        self.setMinimumHeight(22 * len(self.node_groups) + 48)

    @staticmethod
    def _marker_polygon(marker, c, r):
        """CHANGED: polygon for every supported marker (None = circle) so the key matches the map."""
        def regular(n, start_deg, rad=r):
            return QPolygonF([QPointF(c.x() + rad * math.cos(math.radians(start_deg + k * 360 / n)),
                                      c.y() + rad * math.sin(math.radians(start_deg + k * 360 / n)))
                              for k in range(n)])
        def plus(rot_deg):
            w, h = r * 0.38, r * 1.15
            pts = [(-w, -h), (w, -h), (w, -w), (h, -w), (h, w), (w, w),
                   (w, h), (-w, h), (-w, w), (-h, w), (-h, -w), (-w, -w)]
            ca, sa = math.cos(math.radians(rot_deg)), math.sin(math.radians(rot_deg))
            return QPolygonF([QPointF(c.x() + x * ca - y * sa, c.y() + x * sa + y * ca) for x, y in pts])
        if marker == "s":
            return QPolygonF([QPointF(c.x() - r, c.y() - r), QPointF(c.x() + r, c.y() - r),
                              QPointF(c.x() + r, c.y() + r), QPointF(c.x() - r, c.y() + r)])
        if marker == "^":
            return regular(3, -90, r * 1.2)
        if marker == "v":
            return regular(3, 90, r * 1.2)
        if marker == "<":
            return regular(3, 180, r * 1.2)
        if marker == ">":
            return regular(3, 0, r * 1.2)
        if marker == "D":
            return regular(4, -90, r * 1.2)
        if marker == "d":      # CHANGED: thin diamond
            return QPolygonF([QPointF(c.x(), c.y() - r * 1.3), QPointF(c.x() + r * 0.75, c.y()),
                              QPointF(c.x(), c.y() + r * 1.3), QPointF(c.x() - r * 0.75, c.y())])
        if marker == "p":
            return regular(5, -90, r * 1.1)
        if marker == "h":
            return regular(6, 0, r * 1.1)
        if marker == "8":
            return regular(8, 22.5, r * 1.05)
        if marker == "P":
            return plus(0)
        if marker == "X":
            return plus(45)
        if marker == "*":
            pts = []
            for i in range(10):
                ang = -math.pi / 2 + i * math.pi / 5
                rad = r * 1.2 if i % 2 == 0 else r * 0.5
                pts.append(QPointF(c.x() + rad * math.cos(ang), c.y() + rad * math.sin(ang)))
            return QPolygonF(pts)
        return None  # circle / fallback


    def set_visible_node_types(self, visible):
        self.visible_node_types = set(visible)
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            y = 4
            for group in self.node_groups:
                x = 6
                for text, marker, color in group:
                    if QRect(x, y, 110, 16).contains(
                            int(event.position().x()), int(event.position().y())):
                        node_type = next(
                            t for t, (m, c) in self._node_styles.items()
                            if str(t) == text and m == marker and c == color
                        )
                        if node_type in self.visible_node_types:
                            self.visible_node_types.remove(node_type)
                        else:
                            self.visible_node_types.add(node_type)
                        self.update()
                        if self.on_toggle is not None:
                            self.on_toggle(node_type)
                        return
                    x += 110
                y += 22
        super().mousePressEvent(event)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        text_pen = QPen(self.palette().text().color())
        y = 4

        # Draw each marker group on its own row.
        for group in self.node_groups:
            x = 6

            for text, marker, color in group:
                node_type = next(
                    t for t, (m, c) in self._node_styles.items()
                    if str(t) == text and m == marker and c == color
                )
                enabled = node_type in self.visible_node_types
                p.setOpacity(1.0 if enabled else 0.25)
                p.setPen(QPen(QColor("white"), 1))
                p.setBrush(_qcolor(color))

                c = QPointF(x + 7, y + 8)
                poly = self._marker_polygon(marker, c, 6)

                if poly is None:
                    p.drawEllipse(c, 6, 6)
                else:
                    p.drawPolygon(poly)

                p.setPen(text_pen)
                p.drawText(
                    QRect(x + 18, y, 90, 16),
                    Qt.AlignmentFlag.AlignVCenter,
                    text
                )
                p.setOpacity(1.0)

                x += 110

            y += 22

        # Draw edge legend below the node groups.
        y += 4
        x = 6


# =============================================================================
# EXPORTABLE GRAPH
# =============================================================================

class GraphPanel(QWidget):
    FILTERS = {"PNG image (*.png)": ".png", "SVG image (*.svg)": ".svg",
               "CSV data (*.csv)": ".csv"}

    def __init__(self, title, color):
        super().__init__()
        self.title, self.color = title, color
        self.x, self.series = [], {}

        self.figure = Figure(layout="constrained")
        self.canvas = FigureCanvas(self.figure)
        self.ax = self.figure.add_subplot(111)
        self.canvas.setMinimumHeight(190)

        self.export_btn = QPushButton("Export…")
        self.export_btn.clicked.connect(self.export)

        top = QHBoxLayout()
        top.addStretch(1)
        top.addWidget(self.export_btn)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(top)
        layout.addWidget(self.canvas)

    def set_data(self, title, x, series, ylabel, marker_x=None):
        self.title, self.x, self.series = title, list(x), series
        ax = self.ax
        ax.clear()
        has_data = False
        for name, y in series.items():
            y = np.asarray(y, dtype=float)
            has_data |= bool(np.isfinite(y).any())
            ax.plot(self.x, y, label=name, color=self.color, linewidth=1.8)
        if marker_x is not None:
            ax.axvline(marker_x, color="0.4", linestyle=":", linewidth=1)
        if not has_data:
            ax.text(0.5, 0.5, "No data yet", transform=ax.transAxes,
                    ha="center", va="center", color="0.5")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Day")   # CHANGED: was "Simulation step"
        ax.set_ylabel(ylabel)
        ax.set_xlim(0, max(len(self.x) - 1, 1))
        self.canvas.draw_idle()

    def export(self):
        default = self.title.lower().replace(" ", "_")
        path, selected = QFileDialog.getSaveFileName(
            self, "Export graph", default, ";;".join(self.FILTERS))
        if not path:
            return
        ext = os.path.splitext(path)[1].lower()
        if ext not in self.FILTERS.values():
            ext = self.FILTERS.get(selected, ".png")
            path += ext
        if ext == ".csv":
            names = list(self.series)
            with open(path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["day"] + names)   # CHANGED: was "step"
                for i, step in enumerate(self.x):
                    w.writerow([step] + [self.series[n][i] for n in names])
        else:
            self.figure.savefig(path, format=ext[1:], dpi=200)


# =============================================================================
# MAIN WINDOW
# =============================================================================

class MainWindow(QMainWindow):
    def __init__(self, model):
        super().__init__()
        self.setWindowTitle("EnviroGrid / PowerGrid Simulation")
        self.model = model
        self.active_var = None     # variable driving the heatmap (None = base grid)
        self.graph_var = VARIABLES[0]

        # ---------- left side ----------
        self.weather_label = QLabel()
        self.weather_label.setStyleSheet("font-size: 16px; font-weight: bold;")

        '''
        self.grid = GridView(model)
        self.legend = LegendWidget()
        self.symbol_key = SymbolKeyWidget(model)

        legend_row = QHBoxLayout()
        legend_row.addWidget(self.legend, 3)
        legend_row.addWidget(self.symbol_key, 2)
        '''
        self.grid = GridView(model)
        self.legend = LegendWidget()
        self.symbol_key = SymbolKeyWidget(model)
        self.visible_node_types = set(model.node_styles)
        self.symbol_key.on_toggle = self.toggle_node_type

        # Put both legends inside a container so they can be hidden together.
        legend_row = QHBoxLayout()
        legend_row.addWidget(self.legend, 3)
        legend_row.addWidget(self.symbol_key, 2)

        self.legend_container = QWidget()
        self.legend_container.setLayout(legend_row)

        self.legend_check = QCheckBox("Show Legend")
        self.legend_check.setChecked(True)
        self.legend_check.toggled.connect(self.legend_container.setVisible)

        self.play_btn = QPushButton("▶ Play")
        self.play_btn.setFixedWidth(80)
        self.play_btn.clicked.connect(self.toggle_play)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, model.n_steps - 1)
        self.slider.valueChanged.connect(self.refresh)
        self.step_label = QLabel()
        self.step_label.setMinimumWidth(110)

        slider_row = QHBoxLayout()
        slider_row.addWidget(self.play_btn)
        slider_row.addWidget(self.slider, 1)
        slider_row.addWidget(self.step_label)

        left = QVBoxLayout()
        left.addWidget(self.weather_label)
        left.addWidget(self.grid, 1)
        left.addWidget(self.legend_check)
        left.addWidget(self.legend_container)
        left.addLayout(slider_row)

        # ---------- right (collapsible) panel ----------
        self.tab_buttons = {}
        tab_row = QHBoxLayout()
        for var in VARIABLES:
            b = QPushButton(var.capitalize())
            b.setCheckable(True)
            b.clicked.connect(lambda _checked, v=var: self.on_tab_clicked(v))
            self.tab_buttons[var] = b
            tab_row.addWidget(b)

        self.net_check = QCheckBox("Show PowerNet™")
        self.net_check.setChecked(True)
        self.net_check.toggled.connect(self.refresh)

        self.edges_check = QCheckBox("Show Edges")
        self.edges_check.setChecked(True)
        self.edges_check.toggled.connect(self.refresh)

        # ADDED: switch the edge colour between black (default) and white
        self.white_edges_check = QCheckBox("White Edges")
        self.white_edges_check.setChecked(False)
        self.white_edges_check.toggled.connect(self.refresh)

        self.top_graph = GraphPanel("Aggregate", GRAPH_COLORS["top"])
        self.bottom_graph = GraphPanel("Energy supply", GRAPH_COLORS["bottom"])

        inner = QWidget()
        inner.setFixedWidth(PANEL_WIDTH)
        inner_layout = QVBoxLayout(inner)
        inner_layout.addLayout(tab_row)
        inner_layout.addWidget(self.net_check)
        inner_layout.addWidget(self.edges_check)
        inner_layout.addWidget(self.white_edges_check)   # ADDED: directly under "Show Edges"
        inner_layout.addWidget(self.top_graph)
        inner_layout.addWidget(self.bottom_graph)
        inner_layout.addStretch(1)   # blank space reserved for future widgets

        self.panel = QWidget()
        panel_layout = QVBoxLayout(self.panel)
        panel_layout.setContentsMargins(0, 0, 0, 0)
        panel_layout.addWidget(inner)
        self.panel.setFixedWidth(PANEL_WIDTH)

        self.collapse_btn = QToolButton()
        self.collapse_btn.setArrowType(Qt.ArrowType.RightArrow)
        self.collapse_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        self.collapse_btn.setFixedWidth(18)
        self.collapse_btn.clicked.connect(self.toggle_panel)
        self.panel_open = True
        self.panel_anim = QVariantAnimation(self)
        self.panel_anim.setDuration(180)
        self.panel_anim.valueChanged.connect(lambda v: self.panel.setFixedWidth(int(v)))

        central = QWidget()
        root = QHBoxLayout(central)

        left_widget = QWidget()
        left_widget.setLayout(left)
        root.addWidget(left_widget, 1)
        root.addWidget(self.collapse_btn)
        root.addWidget(self.panel)
        self.setCentralWidget(central)
        self.resize(1400, 850)

        # ---------- animation timer ----------
        self.timer = QTimer(self)
        self.timer.setInterval(PLAY_INTERVAL_MS)
        self.timer.timeout.connect(self.advance)

        self.refresh()

    # ----- helpers -----
    def _weather_text(self, step):
        cond = self.model.weather_at(step)
        # CHANGED: that day's temperature from tempHistory, rounded to 0 decimals
        parts = [f"{float(self.model.temperature_at(step)):.0f} {TEMPERATURE_UNIT}"]
        if cond:
            parts.append(f"{WEATHER_ICONS.get(cond, '')} {cond}".strip())
        if WIND_MPH is not None:
            parts.append(f"{WIND_MPH} mph")
        return "   ".join(parts)

    def reload_data(self):
        """Call after the simulation has filled the heat map lists / supply_history."""
        self.model.invalidate_cache()
        self.slider.setRange(0, self.model.n_steps - 1)
        self.refresh()

    # ----- slots -----
    def toggle_node_type(self, node_type):
        if node_type in self.visible_node_types:
            self.visible_node_types.remove(node_type)
        else:
            self.visible_node_types.add(node_type)
        self.symbol_key.set_visible_node_types(self.visible_node_types)
        self.refresh()

    def on_tab_clicked(self, var):
        # Clicking the active tab again returns to the base grid (see notes).
        self.active_var = None if self.active_var == var else var
        if self.active_var:
            self.graph_var = var
        for v, b in self.tab_buttons.items():
            b.setChecked(v == self.active_var)
        self.refresh()

    def toggle_panel(self):
        self.panel_open = not self.panel_open
        self.panel_anim.stop()
        self.panel_anim.setStartValue(self.panel.width())
        self.panel_anim.setEndValue(PANEL_WIDTH if self.panel_open else 0)
        self.panel_anim.start()
        self.collapse_btn.setArrowType(
            Qt.ArrowType.RightArrow if self.panel_open else Qt.ArrowType.LeftArrow)

    def toggle_play(self):
        if self.timer.isActive():
            self.timer.stop()
            self.play_btn.setText("▶ Play")
        else:
            if self.slider.value() >= self.slider.maximum():
                self.slider.setValue(0)
            self.timer.start()
            self.play_btn.setText("⏸ Pause")

    def advance(self):
        if self.slider.value() < self.slider.maximum():
            self.slider.setValue(self.slider.value() + 1)
        else:
            self.toggle_play()   # reached the end -> pause

    def refresh(self, *_):
        step = self.slider.value()
        self.step_label.setText(f"Day {step} / {self.slider.maximum()}")   # CHANGED: was "Step"
        self.weather_label.setText(self._weather_text(step))

        visible_node_types = self.visible_node_types
        self.grid.set_view(
            self.active_var,
            step,
            self.net_check.isChecked(),
            visible_node_types,
            self.edges_check.isChecked(),
            self.model.wind_to_deg(step),   # CHANGED: wind compass
            self.white_edges_check.isChecked()   # ADDED: edge colour toggle
        )

        if self.active_var:
            lo, hi = self.model.value_range(self.active_var)
            label = self.active_var.capitalize()
            if HEATMAP_LOG.get(self.active_var, False):
                label += " (log scale)"
            self.legend.set_heatmap(self.grid.heat_cmap(self.active_var), lo, hi, label)
        else:
            self.legend.set_categories()

        steps = range(self.model.n_steps)
        var = self.graph_var
        self.top_graph.set_data(
            f"{var.capitalize()} - aggregate over all squares", steps,
            {f"{var} ({AGGREGATE_FUNC.__name__})": self.model.aggregate_series(var)},
            f"{var.capitalize()} ({GRAPH_UNITS[var]})", marker_x=step)   # CHANGED: units
        self.bottom_graph.set_data(
            "Net power", steps,   # CHANGED: title was "Aggregate energy supply"
            {f"net power ({POWER_UNIT})": self.model.supply_series()},
            f"Net power ({POWER_UNIT})", marker_x=step)   # CHANGED: units


# =============================================================================
# DATA CENTER PLACEMENT  (ADDED: opened from main.py before the simulation runs)
# =============================================================================

PLACEMENT_COLOR = "#E41A1C"   # ADDED: colour of the "new data center" indicator


class DataCenterPlacementWindow(QWidget):
    """ADDED: shows the EnviroGrid with the current power network. Clicking an empty county
    cell places a new data center indicator there; clicking an indicator removes it.
    "Finalize" closes the window and keeps the placements, "Clear" removes them all.
    Closing the window with X discards the placements."""

    def __init__(self, state, PG):
        super().__init__()
        self.setWindowTitle("Place new data centers")
        # Reuse the main window's grid drawing (grid + network); no heat maps are needed here.
        self.model = SimulationModel(state, [], [], [], PG, pd.DataFrame(), pd.DataFrame(),
                                     [], [], None)
        self.placements = []      # (col, row) cells chosen by the user
        self.finalized = False
        self._markers = None

        self.info = QLabel("Click an empty cell inside the county to place a data center. "
                           "Click a red marker to remove it.")
        self.info.setWordWrap(True)
        self.count_label = QLabel()

        self.grid = GridView(self.model)
        self.grid.compass_ax.set_visible(False)   # no wind data before the simulation
        self.grid.mpl_connect("button_press_event", self._on_click)

        finalize_btn = QPushButton("Finalize placements")
        finalize_btn.clicked.connect(self._finalize)
        clear_btn = QPushButton("Clear placements")
        clear_btn.clicked.connect(self._clear)

        buttons = QHBoxLayout()
        buttons.addWidget(self.count_label, 1)
        buttons.addWidget(clear_btn)
        buttons.addWidget(finalize_btn)

        layout = QVBoxLayout(self)
        layout.addWidget(self.info)
        layout.addWidget(self.grid, 1)
        layout.addLayout(buttons)
        self.resize(1000, 900)
        self._draw_markers()

    # ----- helpers -----
    def _occupied_cells(self):
        """Cells that already hold a power-grid node."""
        return {(int(round(x)), int(round(y))) for x, y in self.model.node_pos.values()}

    def _draw_markers(self):
        if self._markers is not None:
            self._markers.remove()
            self._markers = None
        if self.placements:
            marker = self.model.node_styles.get("datacenter", ("s", None))[0]
            self._markers = self.grid.ax.scatter(
                [c for c, r in self.placements], [r for c, r in self.placements],
                marker=marker, s=120, c=PLACEMENT_COLOR, edgecolors="white",
                linewidths=1.2, zorder=5)
        n = len(self.placements)
        self.count_label.setText(f"{n} new data center{'s' if n != 1 else ''} placed")
        self.grid.draw_idle()

    # ----- events -----
    def _on_click(self, event):
        if event.inaxes is not self.grid.ax or event.xdata is None or event.button != 1:
            return
        col, row = int(round(event.xdata)), int(round(event.ydata))

        # Clicking on (or right next to) an indicator removes it.
        for p in self.placements:
            if math.hypot(p[0] - event.xdata, p[1] - event.ydata) <= 0.8:
                self.placements.remove(p)
                self.info.setText(f"Removed the data center at (col {p[0]}, row {p[1]}).")
                self._draw_markers()
                return

        if not (0 <= row < self.model.rows and 0 <= col < self.model.cols) \
                or self.model.state_array[row, col] < 0:
            self.info.setText("That cell is outside the county - choose a coloured cell.")
            return
        if (col, row) in self._occupied_cells():
            self.info.setText(f"(col {col}, row {row}) already holds a power-grid node - choose an empty cell.")
            return
        self.placements.append((col, row))
        self.info.setText(f"Placed a data center at (col {col}, row {row}). Click it again to remove it.")
        self._draw_markers()

    def _clear(self):
        self.placements.clear()
        self.info.setText("All placements cleared.")
        self._draw_markers()

    def _finalize(self):
        self.finalized = True
        self.close()


def addDataCentersToNetwork(PG, cells):
    """ADDED: add a data center node at each (col, row) cell and connect it to the nearest
    distribution substation (dsub). Attributes are copied from an existing data center when
    there is one (so the AI-training / generator functions find what they need), otherwise
    type="datacenter" and status="online" only. Node ids use the same form as the existing
    ids: the string "(col, row)" or the tuple (col, row). Returns the new node ids."""
    def cell_of(n):
        n = ast.literal_eval(n) if isinstance(n, str) else n
        return int(n[0]), int(n[1])

    string_ids = any(isinstance(n, str) for n in PG.nodes)
    template = next((dict(d) for n, d in PG.nodes(data=True) if node_type_of(d) == "datacenter"), {})
    template.update({"type": "datacenter", "status": "online"})

    # Feed from the nearest dsub; fall back to the next tier up if the network has none.
    plant_types = {"solar", "hydroelectric", "wind", "thermal", "nuclear", "coal", "gas"}
    suppliers = ([n for n, d in PG.nodes(data=True) if node_type_of(d) == "dsub"]
                 or [n for n, d in PG.nodes(data=True) if node_type_of(d) == "tsub"]
                 or [n for n, d in PG.nodes(data=True) if node_type_of(d) in plant_types])

    added = []
    for col, row in cells:
        node = f"({col}, {row})" if string_ids else (col, row)
        PG.add_node(node, **template)
        if suppliers:
            nearest = min(suppliers, key=lambda s: (cell_of(s)[0] - col) ** 2 + (cell_of(s)[1] - row) ** 2)
            PG.add_edge(nearest, node)
        else:
            print(f"WARNING: no substation or power plant to connect the data center at {node} to.")
        added.append(node)
    return added


def placeDataCenters(state, PG):
    """ADDED: open the placement window, wait until it is closed, then add the finalized data
    centers to PG (connected to their nearest dsub). Returns the list of new node ids
    (empty if nothing was placed or the window was closed without finalizing)."""
    app = QApplication.instance() or QApplication(sys.argv)
    window = DataCenterPlacementWindow(state, PG)
    window.show()
    app.exec()
    if not window.finalized or not window.placements:
        return []
    return addDataCentersToNetwork(PG, window.placements)


# =============================================================================

def run(state, airHeatMaps, heatHeatMaps, waterHeatMaps, PG, attributeTable, edgeAttributeTable,
        supplyHistory, weatherHistory, temperature,
        tempHistory=None, windDirHistory=None,   # CHANGED: per-day temperature and wind directions
        statusHistory=None):                     # CHANGED: per-day node statuses
    """Entry point called from main.py (runGUI). Blocks until the window closes."""
    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow(SimulationModel(state, airHeatMaps, heatHeatMaps, waterHeatMaps, PG, attributeTable,
                                        edgeAttributeTable, supplyHistory,
                                        weatherHistory, temperature,
                                        tempHistory, windDirHistory, statusHistory))   # CHANGED
    window.show()
    return app.exec()
