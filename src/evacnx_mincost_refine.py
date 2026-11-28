"""
evacnx_mincost_refine: Phase 2 Min-Cost Refinement for Wildfire Evacuation

Min-cost re-optimization on a reduced wildfire-time-expanded network (WTEN).

Assumptions
-----------
- The input WTEN `ten` is the processed WTEN used in the max-flow stage,
  wildfire constraints are already applied (removed time-nodes, reduced capacities).
- WTEN nodes have attribute `name` formatted as '<orig_plus_1>-<time_level>',
  consistent with the convention used in `evacnx_min_cost_max_flow`.

Core feature
------------
Build a new WTEN that keeps ONLY the ORIGINAL nodes used by the max-flow solution,
replicated across ALL time levels (where they exist in the processed WTEN), and
solve a MIN-COST flow problem that routes exactly the evacuated population.

Objective (default weights)
---------------------------
Let f be flow on an edge.
- Arrival-time penalty at sinks: 2 * t * f  (applied when entering the absorbing sink)
- Movement penalty (each move edge): 1 * f
- Waiting penalty (holdover edges): 0.5 * f

Internally costs are scaled by `cost_scale` (default 2) so all costs are integers.

Outputs
-------
- cost_total (scaled and unscaled)
- flow_dict_min_cost
- ten_used_all_times (WTEN subgraph)
- ten_used_all_times_colored (for plotting)

"""

from __future__ import annotations

from typing import Dict, Tuple, Optional, Set, Any, List, Iterable
from dataclasses import dataclass


import math
import networkx as nx

# Optional heavy deps (only needed for wildfire polygon construction / plotting)
try:
    import pandas as pd
    import glob
    import os
    import numpy as np
    from shapely.geometry import box
    from shapely.ops import unary_union
except Exception:  # pragma: no cover
    pd = None  # type: ignore
    glob = None  # type: ignore
    os = None  # type: ignore
    np = None  # type: ignore
    box = None  # type: ignore
    unary_union = None  # type: ignore

# Plotting-specific deps (optional)
try:
    import osmnx as ox
    import geopandas as gpd
    import matplotlib.pyplot as plt
    import contextily as cx
except Exception:  # pragma: no cover
    ox = None  # type: ignore
    gpd = None  # type: ignore
    plt = None  # type: ignore
    cx = None  # type: ignore



# -----------------------------
# Fire grids helpers (matching the convention in evacnx_min_cost_max_flow)
# -----------------------------

def load_forest_grids(instance_folder: str) -> List[pd.DataFrame]:
    """Load ForestGrid*.csv files from a Cell2Fire instance folder.

    FIX: sorted by NUMERIC index (0, 1, 2, ..., 10, 11, ...), not lexicographic.
    Lexicographic sort would scramble the fire trajectory.
    """
    import re
    def _numeric_idx(path):
        m = re.search(r"ForestGrid(\d+)\.csv$", os.path.basename(path))
        return int(m.group(1)) if m else -1

    pattern = os.path.join(instance_folder, "ForestGrid*.csv")
    files = sorted(glob.glob(pattern), key=_numeric_idx)
    if not files:
        raise FileNotFoundError(f"ForestGrid*.csv was not found in {instance_folder}")

    grids: List[pd.DataFrame] = []
    for f in files:
        df = pd.read_csv(f)
        df = df.apply(pd.to_numeric)
        grids.append(df)

    nrows, ncols = grids[0].shape
    for g in grids[1:]:
        if g.shape != (nrows, ncols):
            raise ValueError("All ForestGridXX grids must be the same size")

    return grids


def build_fire_polygons_from_forest_grids(
    G: nx.Graph,
    grids: List[pd.DataFrame],
    margin_factor: float = 0.0,
    orientation: str = "none",
) -> List[Optional[Any]]:
    """Build one (Multi)Polygon per time step from 0/1 grids."""
    gdf_nodes = ox.graph_to_gdfs(G, nodes=True, edges=False)
    minx, miny, maxx, maxy = gdf_nodes.total_bounds

    dx = maxx - minx
    dy = maxy - miny
    minx -= margin_factor * dx
    maxx += margin_factor * dx
    miny -= margin_factor * dy
    maxy += margin_factor * dy

    nrows, ncols = grids[0].shape

    if orientation in ("rot90_cw", "rot90_ccw"):
        cell_width = (maxx - minx) / nrows
        cell_height = (maxy - miny) / ncols
    else:
        cell_width = (maxx - minx) / ncols
        cell_height = (maxy - miny) / nrows

    fire_polygons: List[Optional[Any]] = []

    for grid in grids:
        vals = grid.values
        cell_polys = []

        for r in range(nrows):
            for c in range(ncols):
                if vals[r, c] <= 0:
                    continue

                if orientation == "none":
                    x1 = minx + c * cell_width
                    x2 = x1 + cell_width
                    y2 = maxy - r * cell_height
                    y1 = y2 - cell_height
                elif orientation == "flip_ud":
                    x1 = minx + c * cell_width
                    x2 = x1 + cell_width
                    y1 = miny + r * cell_height
                    y2 = y1 + cell_height
                elif orientation == "flip_lr":
                    x1 = maxx - (c + 1) * cell_width
                    x2 = x1 + cell_width
                    y2 = maxy - r * cell_height
                    y1 = y2 - cell_height
                elif orientation == "flip_both":
                    x1 = maxx - (c + 1) * cell_width
                    x2 = x1 + cell_width
                    y1 = miny + r * cell_height
                    y2 = y1 + cell_height
                elif orientation == "rot90_cw":
                    x1 = minx + r * cell_width
                    x2 = x1 + cell_width
                    y2 = maxy - c * cell_height
                    y1 = y2 - cell_height
                elif orientation == "rot90_ccw":
                    x1 = minx + (nrows - 1 - r) * cell_width
                    x2 = x1 + cell_width
                    y1 = miny + c * cell_height
                    y2 = y1 + cell_height
                else:
                    raise ValueError(f"Unknown orientation: {orientation}")

                cell_polys.append(box(x1, y1, x2, y2))

        fire_polygons.append(unary_union(cell_polys) if cell_polys else None)

    return fire_polygons


# -----------------------------
# WTEN helpers
# -----------------------------

def parse_wten_node_name(name: str) -> Tuple[int, int]:
    """Parse WTEN node `name` like '125-10' to (orig_node, time_level)."""
    orig_str, lvl_str = str(name).split('-')
    orig_node = int(orig_str) - 1
    time_level = int(lvl_str)
    return orig_node, time_level


def node_orig_time(ten: nx.DiGraph, n: Any) -> Tuple[Optional[int], Optional[int]]:
    """Return (orig, lvl) from ten.nodes[n]['name']; None if missing."""
    data = ten.nodes[n]
    name = data.get('name')
    if name is None:
        return None, None
    try:
        orig, lvl = parse_wten_node_name(name)
        return orig, lvl
    except Exception:
        return None, None


def infer_T_and_orig_count(ten: nx.DiGraph) -> Tuple[int, int]:
    """Infer time horizon T and number of original nodes from a WTEN."""
    max_lvl = -1
    max_orig = -1
    for n, data in ten.nodes(data=True):
        name = data.get('name')
        if not name:
            continue
        try:
            orig, lvl = parse_wten_node_name(name)
        except Exception:
            continue
        if orig >= 0:
            max_orig = max(max_orig, orig)
        if lvl >= 0:
            max_lvl = max(max_lvl, lvl)
    return max_lvl + 1, max_orig + 1


@dataclass(frozen=True)
class UsedSets:
    used_orig_nodes: Set[int]
    used_sources: Dict[int, int]  # orig_source -> evacuated amount
    used_sinks: Set[int]          # orig sink nodes that received evac
    total_evacuated: int
    used_source_nodes: Optional[Dict[Any, int]] = None  # nodo de la red -> oferta (anclaje exacto)


def extract_used_sets_from_solution(ten: nx.DiGraph, flow_dict: Dict) -> UsedSets:
    """Extract used original nodes, used sources/sinks and totals from a max-flow solution."""
    # In your WTEN: super source is node 0; super sink is max node.
    s = 0
    t = max(ten.nodes)

    used_orig: Set[int] = set()

    # sources = edges out of super source with positive flow
    used_sources: Dict[int, int] = {}
    used_source_nodes: Dict[Any, int] = {}
    if s in flow_dict:
        for v, f in flow_dict[s].items():
            if f and f > 0:
                orig_v, lvl_v = node_orig_time(ten, v)
                if orig_v is not None and orig_v >= 0:
                    used_sources[orig_v] = used_sources.get(orig_v, 0) + int(round(f))
                    used_source_nodes[v] = used_source_nodes.get(v, 0) + int(round(f))
                    used_orig.add(orig_v)

    # sinks = edges into super sink with positive flow
    used_sinks: Set[int] = set()
    total_evacuated = 0
    for u, nbrs in flow_dict.items():
        if t not in nbrs:
            continue
        f = nbrs[t]
        if f and f > 0:
            orig_u, lvl_u = node_orig_time(ten, u)
            if orig_u is not None and orig_u >= 0:
                used_sinks.add(orig_u)
                used_orig.add(orig_u)
                total_evacuated += int(round(f))

    # intermediate used nodes: any positive-flow edge between time-nodes
    for u, nbrs in flow_dict.items():
        for v, f in nbrs.items():
            if not f or f <= 0:
                continue
            if u in (s, t) or v in (s, t):
                continue
            orig_u, _ = node_orig_time(ten, u)
            orig_v, _ = node_orig_time(ten, v)
            if orig_u is not None and orig_u >= 0:
                used_orig.add(orig_u)
            if orig_v is not None and orig_v >= 0:
                used_orig.add(orig_v)

    if not used_sources:
        raise ValueError("No used sources detected (no positive flow out of WTEN super source node 0).")
    if total_evacuated <= 0:
        raise ValueError("No evacuation detected (no positive flow into WTEN super sink).")

    return UsedSets(
        used_orig_nodes=used_orig,
        used_sources=used_sources,
        used_sinks=used_sinks,
        total_evacuated=total_evacuated,
        used_source_nodes=used_source_nodes,
    )


def build_used_wten_all_times(ten: nx.DiGraph, used_orig_nodes: Set[int]) -> nx.DiGraph:
    """Induced subgraph of `ten` containing ONLY time-nodes whose original node is used.

    Notes:
    - Includes ALL time layers where those nodes exist (if they were removed by fire at time t,
      they won't exist in `ten` and thus won't be included).
    - Drops the original WTEN super source (0) and super sink (max node).
    """
    s = 0
    t = max(ten.nodes)

    keep_nodes: Set[Any] = set()
    for n in ten.nodes:
        if n in (s, t):
            continue
        orig, lvl = node_orig_time(ten, n)
        if orig is None or orig < 0:
            continue
        if orig in used_orig_nodes:
            keep_nodes.add(n)

    H = ten.subgraph(keep_nodes).copy()
    return H


# -----------------------------
# Min-cost model
# -----------------------------

@dataclass
class CostWeights:
    arrival_time: float = 2.0  # per unit flow cost = 2 * t on reaching a sink (as requested)
    steps: float = 1.0         # per unit flow per movement arc
    wait: float = 0.5          # per unit flow per holdover arc (non-sink)
    cost_scale: int = 2        # multiply all costs by this to make them integers (2 -> wait becomes 1)


def _scaled(w: float, scale: int) -> int:
    return int(round(w * scale))


def build_cost_network(
    ten_used: nx.DiGraph,
    used_sources: Dict[int, int],
    used_sinks: Set[int],
    weights: Optional[CostWeights] = None,
    super_sink_id: Any = 'SNK',
    verbose: bool = False,
    source_nodes: Optional[Dict[Any, int]] = None,
) -> nx.DiGraph:
    """Build a min-cost flow network from the used-node WTEN.

    We enforce that once flow reaches a sink time-node, it immediately transfers to `super_sink_id`.
    This makes the arrival-time cost well-defined (cost depends on the sink time-layer).

    Implementation detail:
    - We remove ALL outgoing edges from sink time-nodes (within the WTEN subgraph).
    - We add an edge (sink_time_node -> super_sink_id) with cost proportional to time.

    Supplies/demands:
    - Each used source orig node supplies exactly the amount evacuated in the max-flow solution.
      Supply is anchored at its time-layer 0 node.
    - The super sink has demand equal to total evacuated.
    """
    if weights is None:
        weights = CostWeights()

    scale = int(weights.cost_scale)
    c_arr = _scaled(weights.arrival_time, scale)
    c_step = _scaled(weights.steps, scale)
    c_wait = _scaled(weights.wait, scale)

    # index time-node by (orig, lvl)
    idx: Dict[Tuple[int, int], Any] = {}
    for n in ten_used.nodes:
        orig, lvl = node_orig_time(ten_used, n)
        if orig is None or lvl is None:
            continue
        idx[(orig, lvl)] = n

    # Anclaje de la oferta. Preferente: en los nodos exactos que alimenta la super-fuente
    # (necesario en la red parcial de replanificacion, cuya oferta esta en la capa t*).
    # Si no se entregan, se usa la capa t = 0 de cada origen (comportamiento original).
    if source_nodes:
        source_nodes = {n: int(a) for n, a in source_nodes.items() if n in ten_used.nodes and int(a) > 0}
    source_nodes_t0: Dict[int, Any] = {}
    if not source_nodes:
        for orig, amt in used_sources.items():
            n0 = idx.get((orig, 0))
            if n0 is None:
                lvls = [l for (o, l) in idx if o == orig]
                if not lvls:
                    raise ValueError(f"Used source {orig} has no WTEN node in any time layer.")
                n0 = idx[(orig, min(lvls))]
            source_nodes_t0[orig] = n0
        total_evacuated = int(sum(int(v) for v in used_sources.values()))
    else:
        total_evacuated = int(sum(source_nodes.values()))

    # build new digraph with min-cost attributes expected by network_simplex
    H = nx.DiGraph()

    # add WTEN nodes
    for n, data in ten_used.nodes(data=True):
        H.add_node(n, **data)
        H.nodes[n]['demand'] = 0

    # add super sink
    H.add_node(super_sink_id)
    H.nodes[super_sink_id]['demand'] = total_evacuated

    # set source demands (negative = supply)
    if source_nodes:
        for n0, amt in source_nodes.items():
            H.nodes[n0]['demand'] -= int(amt)
    else:
        for orig, n0 in source_nodes_t0.items():
            H.nodes[n0]['demand'] -= int(used_sources[orig])

    # identify sink time-nodes in used WTEN
    sink_time_nodes: List[Any] = []
    for n in ten_used.nodes:
        orig, lvl = node_orig_time(ten_used, n)
        if orig is None or lvl is None:
            continue
        if orig in used_sinks:
            sink_time_nodes.append(n)

    sink_time_set = set(sink_time_nodes)

    # copy edges, skipping outgoing from sink time-nodes to force immediate absorption
    skipped_out = 0
    for u, v, data in ten_used.edges(data=True):
        if u in sink_time_set:
            skipped_out += 1
            continue

        orig_u, _ = node_orig_time(ten_used, u)
        orig_v, _ = node_orig_time(ten_used, v)

        # capacity
        cap = data.get('upper', None)
        if cap is None:
            # fall back
            cap = data.get('capacity', 0)
        cap_i = int(math.floor(cap)) if cap is not None else 0
        if cap_i <= 0:
            continue

        # cost
        if orig_u is not None and orig_v is not None and orig_u == orig_v:
            w = c_wait
        else:
            w = c_step

        H.add_edge(u, v, capacity=cap_i, weight=int(w))

    # add sink -> super sink edges with arrival-time cost
    # Big-M capacity: total evacuated is enough.
    for n in sink_time_nodes:
        orig, lvl = node_orig_time(ten_used, n)
        if orig is None or lvl is None:
            continue
        # arrival-time cost per unit flow
        w = int(c_arr * int(lvl))
        H.add_edge(n, super_sink_id, capacity=total_evacuated, weight=w)

    if verbose:
        print(f"[build_cost_network] nodes={H.number_of_nodes()} edges={H.number_of_edges()} skipped_outgoing_from_sinks={skipped_out}")
        print(f"[build_cost_network] total_evacuated={total_evacuated} | cost_scale={scale} (arrival={c_arr}, step={c_step}, wait={c_wait})")

    # sanity: demands sum to 0
    dsum = sum(int(H.nodes[n].get('demand', 0)) for n in H.nodes)
    if dsum != 0:
        raise ValueError(f"Demand balance failed: sum(demand)={dsum} (should be 0).")

    return H


def solve_min_cost(H: nx.DiGraph, verbose: bool = False) -> Tuple[int, Dict]:
    """Solve min-cost flow using network_simplex.

    Returns
    -------
    cost : int
        Total cost (already scaled by `cost_scale` used when building H).
    flow_dict : dict
        NetworkX flow dict.
    """
    if verbose:
        print(f"[solve_min_cost] Solving min-cost flow on nodes={H.number_of_nodes()} edges={H.number_of_edges()}")

    cost, flow = nx.network_simplex(H, demand='demand', capacity='capacity', weight='weight')
    return int(cost), flow


def color_flow_edges(graph: nx.DiGraph, flow_dict: Dict) -> nx.DiGraph:
    """Add edge attribute 'color': red if flow>0, black otherwise."""
    for (u, v) in graph.edges:
        graph[u][v]['color'] = (0, 0, 0)
        f = 0
        if u in flow_dict and v in flow_dict[u]:
            f = flow_dict[u][v]
        if f and f > 0:
            graph[u][v]['color'] = (1, 0, 0)
    return graph


def get_wten_flows(
    ten: nx.DiGraph,
    flow_dict: Dict,
    time_int: Optional[int] = None,
    ignore_holdover: bool = True,
    aggregate: bool = True,
) -> List[Tuple[int, int, int, int]]:
    """Extract flows as tuples: (t, orig_u, orig_v, flow).

    This is a lightweight version (no G required).
    """
    flows: List[Tuple[int, int, int, int]] = []

    for u, nbrs in flow_dict.items():
        for v, f in nbrs.items():
            if not f or f <= 0:
                continue

            ou, tu = node_orig_time(ten, u)
            ov, tv = node_orig_time(ten, v)
            if ou is None or ov is None or tu is None or tv is None:
                continue
            if ou < 0 or ov < 0:
                continue

            # only consider the time layer of the tail node
            if time_int is not None and tu != time_int:
                continue

            if ignore_holdover and ou == ov:
                continue

            flows.append((tu, ou, ov, int(round(f))))

    if not aggregate:
        return flows

    agg: Dict[Tuple[int, int, int], int] = {}
    for t, i, j, f in flows:
        agg[(t, i, j)] = agg.get((t, i, j), 0) + f

    return [(t, i, j, agg[(t, i, j)]) for (t, i, j) in agg.keys()]


# -----------------------------
# End-to-end convenience function
# -----------------------------

def refine_solution_to_min_cost(
    ten_processed: nx.DiGraph,
    flow_dict_max: Dict,
    weights: Optional[CostWeights] = None,
    verbose: bool = False,
) -> Tuple[UsedSets, nx.DiGraph, nx.DiGraph, int, Dict]:
    """End-to-end: build used-node WTEN, build cost network, solve min-cost.

    Returns
    -------
    used : UsedSets
    ten_used : nx.DiGraph
        WTEN restricted to used original nodes across all existing time layers.
    cost_graph : nx.DiGraph
        Graph solved by network_simplex (includes super sink 'SNK').
    cost : int
        Total scaled cost.
    flow_dict : dict
        Min-cost flow dict.
    """
    # FIX: handle the M=0 case gracefully. If the input flow has no positive
    # delivery (e.g., the blind plan failed entirely under the real fire),
    # there is nothing to refine. Return a sentinel result instead of raising.
    s = 0
    t = max(ten_processed.nodes)
    total_in = 0.0
    if isinstance(flow_dict_max, dict):
        for u, nbrs in flow_dict_max.items():
            if t in nbrs and nbrs[t] and nbrs[t] > 0:
                total_in += nbrs[t]
    if total_in <= 0:
        if verbose:
            print("[refine] flow_dict_max has zero delivered flow; skipping refinement.")
        empty_used = UsedSets(
            used_orig_nodes=set(),
            used_sources={},
            used_sinks=set(),
            total_evacuated=0,
        )
        empty_ten = nx.DiGraph()
        empty_cost_graph = nx.DiGraph()
        return empty_used, empty_ten, empty_cost_graph, 0, dict(flow_dict_max)

    used = extract_used_sets_from_solution(ten_processed, flow_dict_max)
    ten_used = build_used_wten_all_times(ten_processed, used.used_orig_nodes)
    cost_graph = build_cost_network(
        ten_used,
        used_sources=used.used_sources,
        used_sinks=used.used_sinks,
        weights=weights,
        verbose=verbose,
        source_nodes=used.used_source_nodes,
    )
    cost, flow = solve_min_cost(cost_graph, verbose=verbose)
    return used, ten_used, cost_graph, cost, flow


# -----------------------------
# Plotting (static) + pseudo-animation (frame-by-frame)
# -----------------------------

def plot_cost_solution_static(
    G: nx.Graph,
    ten: nx.DiGraph,
    flow_dict: Dict,
    fire_polys: Optional[List[Any]] = None,
    t: int = 0,
    cumulative: bool = True,
    basemap: bool = False,
    max_linewidth: float = 6.0,
):
    """Static plot of (fire at time t) and evacuation flows up to t."""
    g_edges = ox.graph_to_gdfs(G, nodes=False, edges=True)
    g_nodes = ox.graph_to_gdfs(G, nodes=True, edges=False)

    orig_crs = g_nodes.crs
    edges_3857 = g_edges.to_crs(epsg=3857).reset_index()
    nodes_3857 = g_nodes.to_crs(epsg=3857)

    U = edges_3857['u'].to_numpy()
    V = edges_3857['v'].to_numpy()

    segs = []
    for geom in edges_3857.geometry:
        xs, ys = geom.xy
        segs.append(np.column_stack([xs, ys]))

    from matplotlib.collections import LineCollection

    fig, ax = plt.subplots(figsize=(10, 10))
    edges_3857.plot(ax=ax, linewidth=0.4, alpha=0.35)

    # collect flows
    T = infer_T_and_orig_count(ten)[0]
    times = list(range(0, min(t, T - 1) + 1))

    dd: Dict[Tuple[int, int], int] = {}
    for tt in (times if cumulative else [t]):
        for _, i, j, f in get_wten_flows(ten, flow_dict, time_int=tt, ignore_holdover=True, aggregate=True):
            dd[(i, j)] = dd.get((i, j), 0) + f

    maxf = max(dd.values()) if dd else 1
    widths = np.zeros(len(segs))
    for idx in range(len(segs)):
        u = int(U[idx]); v = int(V[idx])
        f = dd.get((u, v), dd.get((v, u), 0))
        if f > 0:
            widths[idx] = max_linewidth * (f / maxf)

    flow_lc = LineCollection(segs, linewidths=widths, alpha=0.85)
    ax.add_collection(flow_lc)

    # fire
    if fire_polys is not None and 0 <= t < len(fire_polys) and fire_polys[t] is not None:
        gser = gpd.GeoSeries([fire_polys[t]], crs=orig_crs).to_crs(epsg=3857)
        geom = gser.iloc[0]
        if geom.geom_type == 'Polygon':
            xs, ys = geom.exterior.xy
            ax.fill(xs, ys, alpha=0.25)
        elif geom.geom_type == 'MultiPolygon':
            for poly in geom.geoms:
                xs, ys = poly.exterior.xy
                ax.fill(xs, ys, alpha=0.25)

    if basemap:
        try:
            cx.add_basemap(ax, source=cx.providers.CartoDB.Positron)
        except Exception:
            pass

    ax.axis('off')
    ax.set_title(f"t={t} | {'cumulative' if cumulative else 'period'}")
    return fig, ax


def play_frames(
    G: nx.Graph,
    ten: nx.DiGraph,
    flow_dict: Dict,
    fire_polys: Optional[List[Any]] = None,
    start_t: int = 0,
    end_t: Optional[int] = None,
    cumulative: bool = True,
    pause_seconds: float = 0.35,
    basemap: bool = False,
    clear_output_each_frame: bool = True,
    max_linewidth: float = 6.0,
):
    """Pseudo-animation: redraw the same plot for each time step in a notebook."""
    import time
    from IPython.display import display, clear_output

    T, _ = infer_T_and_orig_count(ten)
    if end_t is None:
        end_t = T - 1

    fig = None
    for t in range(start_t, end_t + 1):
        if clear_output_each_frame:
            clear_output(wait=True)
        fig, ax = plot_cost_solution_static(
            G=G,
            ten=ten,
            flow_dict=flow_dict,
            fire_polys=fire_polys,
            t=t,
            cumulative=cumulative,
            basemap=basemap,
            max_linewidth=max_linewidth,
        )
        display(fig)
        time.sleep(max(0.0, pause_seconds))
    return fig
