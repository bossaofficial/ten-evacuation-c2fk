"""
evacnx_min_cost_max_flow: Time-Expanded Network Evacuation Planning

This module implements an end-to-end evacuation planning pipeline for wildfire
scenarios using time-expanded networks (TEN/WTEN). It integrates road networks
from OpenStreetMap (OSMnx), fire simulations from Cell2Fire+KITRAL, and solves
maximum-flow problems to compute optimal evacuation schedules.

Key Concepts
------------
Time-Expanded Network (TEN/WTEN):
    A directed acyclic graph that represents routing decisions across both space
    (road network nodes) and time. Nodes are indexed by:
        ten_node_id = (orig_node + 1) + t * n_orig
    where orig_node is the original graph node index, t is the time level, and
    n_orig is the count of original nodes.

Super-source and super-sink:
    super_source = 0 (sources demand)
    super_sink   = max(ten.nodes) + 1 (absorbs all flow)

Monotonic Blocking:
    Once a node is blocked by fire, it remains blocked for all future time steps.
    This property is enforced during network construction via removed_nodes_mat.

Core Pipeline
--------------
1. Road network construction: Load and augment the OSMnx graph with capacities
   and supply/demand attributes.
2. Fire data ingestion: Load Cell2Fire raster outputs (ForestGridXX.csv).
3. Fire polygon construction: Build fire polygons from grid data for each time
   step, mapping to the road network's coordinate system.
4. WTEN construction: Build a time-expanded network with monotonic blocking,
   incorporating fire impact on node/edge capacity.
5. Max-flow solving: Compute maximum using NetworkX with
   shortest augmenting path (Dinic/Edmonds-Karp variant).
6. Horizon expansion: Iteratively extend the time horizon T until all
   population is evacuated or a maximum time limit is reached.
7. Replanning (evac_update): Truncate and update the WTEN based on new fire
   predictions, then re-solve.
8. Visualization: Animate evacuation and fire spread over time.

Public API
----------
Main workflow functions:
  - construct_orig_graph: Build the original road network graph.
  - det_num_int: Compute the minimum time interval (evacuation period) needed
    to evacuate all population under initial fire scenario.
  - evac_update: Replan evacuation after receiving updated fire predictions.
  - animate_evac_and_fire: Visualize and fire spread.

Helper functions:
  - build_fire_polygons_from_forest_grids: Convert raster grids to polygons.
  - create_fire_mat / create_fire_mat_from_grids: Track fire spread over time.
  - add_s_t: Add super-source and super-sink to the TEN.
  - get_wten_flows: Extract and parse evacuation flows.

Dependencies
------------
- networkx: Graph algorithms and maximum-flow computation.
- osmnx: OpenStreetMap data and road network construction.
- shapely: Geometric operations for fire polygons and intersection tests.
- geopandas: Spatial indexing and CRS transformations.
- pandas: Data I/O and manipulation.
- numpy: Numerical arrays and operations.
- matplotlib, contextily: Visualization and map tiles.
- scipy: Spline interpolation for vehicle capacity curves (Moore method).

Note on Naming
--------------
Despite the module name "min_cost_max_flow", the current implementation solves
only the max-flow problem. Cost attributes are retained for backward compatibility
but are not used by the solver.
"""
from shapely.geometry import box
import pandas as pd
import glob
import os
import numpy as np
import networkx as nx
import math
import time
from scipy.interpolate import UnivariateSpline
import osmnx as ox
import matplotlib.pyplot as plt
from pyproj import CRS, Transformer
from shapely.geometry import Point
from shapely.geometry import Polygon
from shapely.ops import transform
from shapely.ops import unary_union
from networkx.algorithms.flow import shortest_augmenting_path
import geopandas as gpd
import contextily as cx


def _ten_node_of_orig_at_time(orig_node, t, n_orig):
    """
    Convert a node from the original graph G to its corresponding node in the TEN
    at time t.

    Parameters
    ----------
    orig_node : int
        Node index in the original graph
    t : int
        Time level in the TEN
    n_orig : int
        Number of nodes in the original graph

    Returns
    -------
    int
        Corresponding node ID in the TEN using convention:
        ten_node_id = (orig_node + 1) + t * n_orig
    """
    return (orig_node + 1) + t * n_orig


def enforce_waypoint_for_one_source(G, s_t_ten, T, source_orig, via_orig, verbose=False):
    """
    Enforce that any flow from source_orig to the super-sink passes through via_orig.

    Forces evacuation flow from a specific source to pass through a required
    waypoint before reaching the super-sink. This constraint applies only to
    the specified source and does not enforce other origins.

    Parameters
    ----------
    G : NetworkX MultiDiGraph
        Original road network (prepared with sup_dem)
    s_t_ten : NetworkX DiGraph
        TEN with super-source (0) and super-sink (max node)
    T : int
        Time horizon (count of intervals)
    source_orig : int
        ID of the source node to enforce
    via_orig : int
        ID of the waypoint node that must be traversed
    verbose : bool, optional
        Print diagnostics (default=False)

    Returns
    -------
    NetworkX DiGraph
        Auxiliary graph H with state-duplication gadget for the constraint
    """
    H = nx.DiGraph()

    n_orig = len(G.nodes)
    s = 0
    t_sink = max(s_t_ten.nodes)

    BIG = 10**15  # Large practical infinity for upper bound

    # nodes base (excluye s y t)
    base_nodes = [u for u in s_t_ten.nodes if u not in (s, t_sink)]
    state0 = {}
    state1 = {}

    # Create state duplication
    next_id = 1
    for u in base_nodes:
        data = dict(s_t_ten.nodes[u])
        state0[u] = next_id
        H.add_node(next_id, **data, _state=0)
        next_id += 1
        state1[u] = next_id
        H.add_node(next_id, **data, _state=1)
        next_id += 1

    # agrega s y t tal cual
    H.add_node(s, **s_t_ten.nodes[s])
    H.add_node(t_sink, **s_t_ten.nodes[t_sink])

    # node id of the special super-source within the TEN at t=0
    src_t0 = _ten_node_of_orig_at_time(source_orig, 0, n_orig)

    # todos los "via" posibles en el time
    via_nodes = set(_ten_node_of_orig_at_time(via_orig, tt, n_orig) for tt in range(T))

    # 1) Arcos desde super-source: solo el source especial entra a estado0
    for _, v, edata in s_t_ten.out_edges(s, data=True):
        cap = edata.get("upper", 0)
        if cap <= 0:
            continue

        if v == src_t0:
            H.add_edge(s, state0[v], upper=cap, lower=0, cost=edata.get("cost", 0))
        else:
            # Other sources enter state1 (not forced)
            if v in state1:
                H.add_edge(s, state1[v], upper=cap, lower=0, cost=edata.get("cost", 0))

    # 2) Arcos hacia super-sink: SOLO desde estado1
    for u, _, edata in s_t_ten.in_edges(t_sink, data=True):
        cap = edata.get("upper", 0)
        if cap <= 0:
            continue
        if u in state1:
            H.add_edge(state1[u], t_sink, upper=cap, lower=0, cost=edata.get("cost", 0))

    # 3) Shared capacity for each internal arc u -> v (u,v != s,t):
    #    gadget: edge_in -> edge_out con upper=cap
    for u, v, edata in s_t_ten.edges(data=True):
        if u in (s, t_sink) or v in (s, t_sink):
            continue

        cap = edata.get("upper", 0)
        if cap <= 0:
            continue

        # estado 0
        edge_in0 = next_id; next_id += 1
        edge_out0 = next_id; next_id += 1
        H.add_node(edge_in0, _edge_gadget=True, _state=0)
        H.add_node(edge_out0, _edge_gadget=True, _state=0)
        
        H.add_edge(edge_in0, edge_out0, upper=cap, lower=0, cost=edata.get("cost", 0))
        H.add_edge(state0[u], edge_in0, upper=BIG, lower=0)
        H.add_edge(edge_out0, state0[v], upper=BIG, lower=0)
        
        # estado 1
        edge_in1 = next_id; next_id += 1
        edge_out1 = next_id; next_id += 1
        H.add_node(edge_in1, _edge_gadget=True, _state=1)
        H.add_node(edge_out1, _edge_gadget=True, _state=1)

        H.add_edge(edge_in1, edge_out1, upper=cap, lower=0, cost=edata.get("cost", 0))
        H.add_edge(state1[u], edge_in1, upper=BIG, lower=0)
        H.add_edge(edge_out1, state1[v], upper=BIG, lower=0)

    # 4) State transition: when at via node in state0, can move to state1
    for vn in via_nodes:
        if vn in state0 and vn in state1:
            H.add_edge(state0[vn], state1[vn], upper=BIG, lower=0, cost=0)

    if verbose:
        print(f"[must_pass] TEN transform: nodes={H.number_of_nodes()} edges={H.number_of_edges()}")

    return H
    
def load_forest_grids(instance_folder):
    """
    Load all ForestGridXX.csv files from a folder (ForestGrid0, ForestGrid1, ...).
    Returns a list of DataFrames, ordered by the numeric index in the filename.

    FIX: previous version used plain sorted() which is lexicographic. For
    files 0..42, that produces the order 0,1,10,11,...,19,2,20,...,29,3,...
    scrambling the fire trajectory. This version sorts by the integer
    extracted from "ForestGrid<N>.csv".
    """
    import re
    def _numeric_idx(path):
        m = re.search(r"ForestGrid(\d+)\.csv$", os.path.basename(path))
        return int(m.group(1)) if m else -1

    pattern = os.path.join(instance_folder, "ForestGrid*.csv")
    files = sorted(glob.glob(pattern), key=_numeric_idx)

    if not files:
        raise FileNotFoundError(f"ForestGrid*.csv was not found in {instance_folder}")

    grids = []
    for f in files:
        df = pd.read_csv(f)
        df = df.apply(pd.to_numeric)
        grids.append(df)

    nrows, ncols = grids[0].shape
    for g in grids[1:]:
        if g.shape != (nrows, ncols):
            raise ValueError("All ForestGridXX grids must be the same size")

    return grids

def build_fire_polygons_from_forest_grids(G, grids, margin_factor=0.0, orientation="none"):
    """
    Grid Orientation:
    "none" → no change (default)
    "flip_ud" → flip north-south
    "flip_lr" → flip east-west
    "flip_both" → flip on both axes (180° rotation)
    "rot90_cw" → rotate 90° clockwise
    "rot90_ccw" → rotate 90° counterclockwise
    ""
    
    ""
    Construct fire polygons from raster grids (dataframes 0/1), construct a fire polygon per minute,
    Maps each grid cell to to the bounding box of the graph G.
    margin_factor : float
        Expansion factor the rectangle slightly for bounding box (0.1 = 10% larger).
    """
    
    # Bounding box of nodes in the CRS of the graph (projected by osmnx)
    gdf_nodes = ox.graph_to_gdfs(G, nodes=True, edges=False)
    minx, miny, maxx, maxy = gdf_nodes.total_bounds

    dx = maxx - minx
    dy = maxy - miny

    # Margin
    minx -= margin_factor * dx
    maxx += margin_factor * dx
    miny -= margin_factor * dy
    maxy += margin_factor * dy

    nrows, ncols = grids[0].shape

    # Cell dimensions according orientation
    if orientation in ("rot90_cw", "rot90_ccw"):
        # flip rows and columns
        cell_width  = (maxx - minx) / nrows
        cell_height = (maxy - miny) / ncols
    else:
        cell_width  = (maxx - minx) / ncols
        cell_height = (maxy - miny) / nrows

    fire_polygons = []

    for grid in grids:
        vals = grid.values
        cell_polys = []

        for r in range(nrows):
            for c in range(ncols):
                if vals[r, c] <= 0:
                    continue

                # margin according orientation
                if orientation == "none":
                    # original:
                    x1 = minx + c * cell_width
                    x2 = x1 + cell_width
                    y2 = maxy - r * cell_height
                    y1 = y2 - cell_height

                elif orientation == "flip_ud":
                    # flip north-south
                    x1 = minx + c * cell_width
                    x2 = x1 + cell_width
                    y1 = miny + r * cell_height
                    y2 = y1 + cell_height

                elif orientation == "flip_lr":
                    # flip east-west
                    x1 = maxx - (c + 1) * cell_width
                    x2 = x1 + cell_width
                    y2 = maxy - r * cell_height
                    y1 = y2 - cell_height

                elif orientation == "flip_both":
                    # rotate 180°
                    x1 = maxx - (c + 1) * cell_width
                    x2 = x1 + cell_width
                    y1 = miny + r * cell_height
                    y2 = y1 + cell_height

                elif orientation == "rot90_cw":
                    # flip 90° clockwise
                    x1 = minx + r * cell_width
                    x2 = x1 + cell_width
                    y2 = maxy - c * cell_height
                    y1 = y2 - cell_height

                elif orientation == "rot90_ccw":
                    # flip 90° counterclockwise
                    x1 = minx + (nrows - 1 - r) * cell_width
                    x2 = x1 + cell_width
                    y1 = miny + c * cell_height
                    y2 = y1 + cell_height

                else:
                    raise ValueError(f"Unknown orientation: {orientation}")

                cell_polys.append(box(x1, y1, x2, y2))

        fire_polygons.append(unary_union(cell_polys) if cell_polys else None)

    return fire_polygons

def parse_wten_node_name(name):
    """
    Parse a WTEN node name 'name' in WTEN (e.g., '125-10')
    to (orig_node, time_level), where orig_node is the index of G.
    """
    orig_str, lvl_str = str(name).split('-')
    orig_node = int(orig_str) - 1   # WTEN node ids use the (i+1) offset
    time_level = int(lvl_str)
    return orig_node, time_level
    

def get_wten_flows(G, ten, flow_dict, time_int=None,
                   ignore_holdover=True, aggregate=True):
    """
    Extract edges of the WTEN with positive flow and translate them to
    (time_level, orig_u, orig_v, flow).

    Parameters:
    - time_int: si es None, trae todos los times; si es int, solo ese nivel.
    - ignore_holdover: if True, ignore edges where orig_u == orig_v
      (los de 'quedarse en el node').
    - aggregate: if True, sum flows grouped by (time, orig_u, orig_v).

    Devuelve:
    - lista de tuplas (time_level, orig_u, orig_v, flow)
    """
    flows = []

    for u, nbrs in flow_dict.items():
        for v, f in nbrs.items():
            if f <= 0:
                continue
            if u not in ten.nodes or v not in ten.nodes:
                continue
            if 'name' not in ten.nodes[u] or 'name' not in ten.nodes[v]:
                continue  # p.ej. super source/sink

            orig_u, lvl_u = parse_wten_node_name(ten.nodes[u]['name'])
            orig_v, lvl_v = parse_wten_node_name(ten.nodes[v]['name'])

            # We track when flow leaves the source node
            # (nivel del node u)
            if time_int is not None and lvl_u != time_int:
                continue

            # Skip holdover edges if requested
            if ignore_holdover and orig_u == orig_v:
                continue

            flows.append((lvl_u, orig_u, orig_v, f))

    if not aggregate:
        return flows

    # Aggregate by (time, orig_u, orig_v)
    agg = {}
    for t, i, j, f in flows:
        key = (t, i, j)
        agg[key] = agg.get(key, 0) + f

    result = [(t, i, j, f) for (t, i, j), f in agg.items()]
    # sorted by time
    result.sort(key=lambda x: (x[0], x[1], x[2]))
    return result

def create_fire_mat_from_grids(G, grid_fire_polygons, T,
                               removed_node_mat, edge_dist_mat, fire_poly_mat,
                               **kwargs):
    """
    Like create_fire_mat, but using a list of fire polygons
    (one per minute) instead of expanding circles at constant speed.
    """
    removed_node_mat_copy = removed_node_mat.copy()
    edge_dist_mat_copy = edge_dist_mat.copy()
    fire_polygon_mat_copy = fire_poly_mat.copy()

    start = time.time()
    time_ints_done = kwargs.get('start_time_int', len(removed_node_mat))
    output = kwargs.get('verbose', False)

    max_idx = len(grid_fire_polygons) - 1  # Index of the last simulation minute

    for i in range(time_ints_done, T):
        # If the time horizon exceeds the number of grids in ForestGridXX, use the last one
        idx = min(i, max_idx)
        fire_poly = grid_fire_polygons[idx]

        if fire_poly is None:
            nodes_removed, Distancesances = ([], {})
        else:
            nodes_removed, Distancesances = dist_to_fire(G, fire_poly)

        fire_polygon_mat_copy.append(fire_poly)
        removed_node_mat_copy.append(nodes_removed)
        edge_dist_mat_copy.append(Distancesances)

    end = time.time()
    if output:
        print(f"Time to do Fire Poly from grids for Time Horizon {T-1}: {end - start} seconds")

    return (removed_node_mat_copy, edge_dist_mat_copy, fire_polygon_mat_copy)


# ---------------------------------------------------------------
# 1. Road Network Construction
# ---------------------------------------------------------------
MOORE_AFTER_BREAK_SPLINE = UnivariateSpline(
    [20, 30, 40, 50, 60, 70, 80, 90, 100],
    [3.9, 6, 11, 18, 27, 39, 54, 58, 84],
)
MOORE_BEFORE_BREAK_SPLINE = UnivariateSpline(
    [20, 30, 40, 50, 60, 70, 80, 90, 100],
    [6, 8, 11, 14, 17, 19, 22, 25, 28],
)

MOORE_SAFE_BREAKING_DISTANCE = lambda x: MOORE_AFTER_BREAK_SPLINE(
    x
) + MOORE_BEFORE_BREAK_SPLINE(x)

def moore(lanes: float, max_speed: float):
    """
    Vehicle capacity per hour using the Moore formula.

    Returns veh/h = 1000 * max_speed (km/h) / distancia_de_frenado_segura(km/h) * lanes.
    The splines MOORE_*_BREAK_SPLINE interpolate reaction and
    Braking distance is computed from speed. This capacity is stored as attribute 'upper'
    of the movement edges.
    """
    return 1000 * max_speed / MOORE_SAFE_BREAKING_DISTANCE(max_speed) * lanes

def add_capacities(G, method=moore):
    '''
    Parameters: 
    G: a Networkx MultiDigraph
    method: the method with which to calculate road capacity; the default method is the moore method

    Returns:
    returns the MultiDigraph with the edge attribute "upper" for all edges
    '''

    G = G.copy()
    cap = []
    
    for u, v, i in G.edges:
        edge_data = G.get_edge_data(u, v, i)
        raw_lanes = edge_data.get("lanes")
        
        if raw_lanes is None:
            lanes = 1
            
        elif isinstance(raw_lanes, str):
            lanes = int(raw_lanes) / 2  
            
        elif isinstance(raw_lanes, list):
            lanes = sum(int(x) for x in raw_lanes) / 2
            
        G[u][v][i]["upper"] = int(method(lanes, edge_data["speed_kph"]))
    return G

def add_orig_dest(G, sup_dem:[int, np.ndarray]):
    '''
    Parameters:
    G: a NetworkX MultiDiGraph
    sup_dem: an numpy array of tuples of the form (i,b_i) where i is a node in G and b_i is the supply/demand value for node i

    Returns:
    returns the MultiDiGraph G with the node attribute "sup_dem" for all nodes
    '''
    if type(sup_dem) == int:
        for i in G.nodes:
            G._node[i]['sup_dem'] = sup_dem
    else:
        for i in G.nodes:
            G._node[i]['sup_dem'] = sup_dem[i]
    return G

def construct_orig_graph(location, sup_dem_nodes, **kwargs):
    '''
    Parameters:
    location: string with name of city/county/state of place you would like the MultiDiGraph road network of or tuple of the form
              (lat_1, long_1, lat_2, long_2) of lat and long coordinates for a bounding box around location you would like like the 
              MultiDiGraph road network of or tuple of the form (lat_1, long_1) which corresponds to the center of a circle of which 
              you would like like the MultiDiGraph road network of
    sup_dem_nodes: a numpy array of tuples of the form (i, b_i) where i is a node in G and b_i is the supply/demand value for node i

    optional inputs:
    distance: integer, length in meters of the radius for the circle associated with locations of the form (lat_1, long_1); default size of 1,000
    tolerance: integer, distance in meters of nodes in MultiDiGraph which should be contracted; default value of 10
    verbose: boolean for including print statements or not; default value is False

    Returns:
    returns a MultiDiGraph G which includes the added node attribute "sup_dem" and edge attributes "speed", "travel_time",and "upper"
    '''

    distance = kwargs.get('distance',1000)
    tolerance_val = kwargs.get('tolerance',10)
    output = kwargs.get('verbose', False)
    
    start = time.time()
    #import data from osmnx, can input any city, state, etc. 
    if type(location) == str:
        G = ox.project_graph(ox.graph_from_place(location, network_type='drive'))
    elif type(location) == tuple:
        G = ox.graph_from_bbox(location[0],location[1],location[2],location[3], network_type='drive')
        G = ox.project_graph(G)
    else:
        G = ox.graph_from_point((location['lat'][0], location['lon'][0]), network_type='drive', dist = distance)
        G = ox.project_graph(G)
    if output:
        print('Importing Network Complete')

    #get rid of intersections that are not actually intersections
    G = ox.simplification.consolidate_intersections(G, tolerance=tolerance_val, rebuild_graph=True, dead_ends=True, reconnect_edges = True)
    if output:
        print('Consolidation Complete')

    #add edge speeds
    G = ox.add_edge_speeds(G)
    if output:
        print('Speed Added')

    #add travel times
    G = ox.add_edge_travel_times(G)
    if output:
        print('Travel Time Added')

    #add capacities (computed using moore method)
    G = add_capacities(G)
    if output:
        print('Capacities Added')

    sup_dem = np.zeros(len(G.nodes))
    for i,j in sup_dem_nodes:
        sup_dem[i] = j
    G = add_orig_dest(G,sup_dem)
    if output:
        print('Supply and Demand Values Added')

    end = time.time()

    if output:
        print('Time to Build Original Network: ',end-start, ' seconds')
    
    return G

# ---------------------------------------------------------------
# 2. Fire Polygon Construction
# ---------------------------------------------------------------
def geodesic_point_buffer(G, lat, lon, radius):
    """
    Parameters:
    G: NetworkX MultiDiGraph object of road network 
    lat: latitude for center of circle
    lon: longitude for center of circle
    radius: radius of circle in meters

    Returns:
    returns a circle from given latitude, longitude, and radius in the CRS of G
    """
    aeqd_proj = CRS.from_proj4(f"+proj=aeqd +lat_0={lat} +lon_0={lon} +x_0=0 +y_0=0")
    tfmr = Transformer.from_proj(aeqd_proj, aeqd_proj.geodetic_crs)
    buf = Point(0, 0).buffer(radius * 1609.34)  # distance in miles (converts from meters to miles)
    circle = Polygon(transform(tfmr.transform, buf).exterior.coords[:])
    net_trans = Transformer.from_crs(aeqd_proj.geodetic_crs, G.graph['crs'])
    proj_circ = Polygon(transform(net_trans.transform,circle).exterior.coords[:])
    
    return proj_circ

def dist_to_fire(G, fire_poly):
    '''
    Parameters:
    G: NetworkX MultiDiGraph object of road network
    fire_poly: MultiPolygon or Polygon object which represents the fire

    Returnss:
    nodes_removed: list of nodes which intersect fire_poly
    Distances: dictionary of edges with their distance to fire poly

    '''
    ###get geometric objects from G
    gs_nodes = ox.graph_to_gdfs(G,nodes = True,edges = False, node_geometry = True)[['geometry']]
    gs_edges = ox.graph_to_gdfs(G,nodes = False, edges = True)[['geometry']]

    ###Determine which nodes intersect fire_poly and distance of every edge to fire_poly
    nodes_removed = []
    Distances = {}

    for point in gs_nodes['geometry']:
        if point.intersects(fire_poly):
            node = ox.distance.nearest_nodes(G,point.x,point.y,return_dist=False)
            nodes_removed.append(node)
    for i in range(len(gs_edges)):
        entry =  gs_edges.iloc[i]
        dist = entry['geometry'].distance(fire_poly)
        entry = gs_edges.iloc[[i]]
        edge = entry['geometry'].index[0]
        if G.is_multigraph():
            Distances[(edge[0],edge[1],edge[2])] = dist
        elif G.is_directed():
            Distances[(edge[0],edge[1])] = dist
        else:
            raise Exception("Must Input a DiGraph or MultiDiGraph")

    return (nodes_removed, Distances)

def create_fire_mat(G, fire_orig_radii, T, removed_node_mat, edge_dist_mat, fire_poly_mat,**kwargs):
    '''
    Parameters:
    G: NetworkX MultiDiGraph object of road network
    fire_orig_radii : list of tuples of the form (lat, long, init_radius) for the circles of the fire polygon at a time t
    T: time horizon of a time-expanded network
    removed_node_mat: list of lists which contain the nodes which intersect the fire polygon at times t = 0,...,T
    edge_dist_mat: list of lists which contain the the distance of edges to the fire polygon at times t = 0,...,T
    fire_poly_mat: list of lists whcih contain MultiPolygon or Polygons representing a fire polygon at times t = 0,...,T

    optional inputs:
    start_time_int: time t for which you would like to begin creating fire polygons for fire_poly_mat; default is len(removed_node_mat)
    verbose: option to include print statements; defulat is False

    Returnss:
    Returns updated lists of lists for the following objects for all t = 0,...,T (note that T may have changed and therefore more 
    information needed to be added to the previously exists lists of lists)

    removed_node_mat_copy: new removed_node_mat with extra time horizon
    edge_dist_mat_copy: new removed_node_mat with extra time horizon
    fire_polygon_mat_copy: new removed_node_mat with extra time horizon
    '''
    removed_node_mat_copy = removed_node_mat.copy()
    edge_dist_mat_copy = edge_dist_mat.copy()
    fire_polygon_mat_copy = fire_poly_mat.copy()
    
    start = time.time()
    time_ints_done = kwargs.get('start_time_int',len(removed_node_mat))
    output = kwargs.get('verbose', False)
    

    for i in range(time_ints_done, T):
        fire_polys = []
        for entry in fire_orig_radii :
            fire_lat = entry[0]
            fire_long = entry[1]
            init_radius = entry[2]
        
            ###Fire polygon in coordinate system of network
            radius = init_radius+(0.005*i)
            fire_poly_piece = geodesic_point_buffer(G,fire_lat,fire_long,radius)
            fire_polys.append(fire_poly_piece)
        
        ###Union of polygons or Polygon obnect from union of circles
        fire_polygon = unary_union(fire_polys)
        ###3 Determine nodes which have been consumed by fire and distance from edges to fire
        nodes_removed, Distancesances = dist_to_fire(G, fire_polygon)

        ###Update matrices lists of lists
        fire_polygon_mat_copy.append(fire_polygon)
        removed_node_mat_copy.append(nodes_removed)
        edge_dist_mat_copy.append(Distancesances)
        
    end = time.time()
    if output:
        print(f"Time to do Fire Poly for Time Horizon {T-1}: {end - start} seconds")
    
    return (removed_node_mat_copy, edge_dist_mat_copy, fire_polygon_mat_copy)

# ---------------------------------------------------------------
# 3. Time-Expanded Network (WTEN) Construction
# ---------------------------------------------------------------
def time_expand_with_removal_dyn(G, ten, time_int_size, prev_T, curr_T,**kwargs):
    '''
    Parameters:
    G: NetworkX DiGraph or MultiDiGraph object
    ten: Networkx DiGraph which represents a time-expanded netwrok
    time_int_size: integer, interval length for time instances (ex: 1 means each time step is a minute, 2 meanns each time step is 2 minutes)
    prev_T: integer, previous time horizon T
    curr_T: integer, current time horizon T 

    optional inputs:
    removed_nodes_mat: list of lists which represent the Nodes at each time instance; default is empy lists of lists
    Distancesance_mat: list of lists which contains the distance from every edge to the fire for each time instance; default is empy lists of lists
    verbose: boolean for including print statements; default is False

    Returnss:
    Returns a time-expanded network (ten_copy) with time horizon curr_T which has incorporated fire forecast into its construction 
    '''
    start = time.time()
    orig_nodes = list(G.nodes)
    orig_edges = list(G.edges)
    ten_copy = ten.copy()
    percent_cap = 1
    removed_nodes_mat = kwargs.get('removed_nodes_mat',[ [] for _ in range(curr_T)])
    edge_dist_mat = kwargs.get('Distancesance_mat',[ {} for _ in range(curr_T)])
    output = kwargs.get('verbose', False)
    lb_percent = kwargs.get('lb_percent', 0.2)


    ###add in all nodes for time-expanded network
    if prev_T == 0:
        node_num = 1
    else:
        node_num = len(orig_nodes)*prev_T+1
            
    for j in range(prev_T,curr_T):
        for i in range(len(orig_nodes)):
            #check that i is not one of nodes that have been removed during that time interval
            if i not in removed_nodes_mat[j]:
                if j == 0:
                    node_name = f'{i+1}-{j}'
                    ten_copy.add_node(node_num, name = node_name, level = j, sup_dem = G._node[i]['sup_dem'])
                else:
                    node_name = f'{i+1}-{j}'
                    ten_copy.add_node(node_num, name = node_name, level = j, sup_dem = 0)
            node_num += 1
            
    ###Add wait (wait) arcs for ALL nodes (not just sup/dem)
    # FIX: previously only nodes with sup_dem != 0 got wait arcs.
    # The TEN canonical model requires wait arcs in all nodes so that flow
    # holds flow at intermediate nodes at intermediate nodes steps. Without
    # them, min-cost solutions cannot reschedule departures freely;
    # max-flow is unaffected this fix (waits don't increase
    # max-flow), but the refined min-cost solutions become more
    # flexible the replanning behaves realistically.
    BIG_CAP = 10**9
    if prev_T == 0:
        start_time_int = prev_T
    else:
        start_time_int = prev_T-1
    for i in orig_nodes:
        sd = G._node[i].get('sup_dem', 0)
        if sd > 0:
            cap_wait = sd
        elif sd < 0:
            cap_wait = -sd
        else:
            cap_wait = BIG_CAP   # intermediate node: practically unbounded wait
        for j in range(start_time_int, curr_T-1):
            if i not in removed_nodes_mat[j+1]:
                ten_copy.add_edge(
                    (i+1) + (len(orig_nodes)*j),
                    (i+1) + (len(orig_nodes)*(j+1)),
                    upper=cap_wait, lower=0,
                )

    new_nodes = np.array(range((len(orig_nodes)*prev_T)+1, (len(orig_nodes)*curr_T)+1))

    ###Case: of a MultiDiGraph
    if G.is_multigraph():
        for (i,j,k) in orig_edges:
            time_int_end = math.ceil((G[i][j][k]['travel_time']/60)/time_int_size)
            for m in range(0,curr_T-1):
                node_num = (i+1)+(len(orig_nodes)*m)
                if (time_int_end+m < curr_T) and (j not in removed_nodes_mat[time_int_end+m]) and (i not in removed_nodes_mat[m]):
                    ### Determine the capacity the edge can have based on distance to fire
                    if (i,j,k) in edge_dist_mat[m]:
                        if (i,j,k) in edge_dist_mat[m]:
                            if edge_dist_mat[m][(i,j,k)]/time_int_end < lb_percent:
                                percent_cap = 0
                            elif edge_dist_mat[m][(i,j,k)] >= time_int_end:
                                percent_cap = 1
                            else:
                                percent_cap = edge_dist_mat[m][(i,j,k)]/time_int_end
                        else:
                            percent_cap = 1
                    
                    if prev_T == 0 or (node_num)+(j-i)+(len(orig_nodes)*time_int_end) in new_nodes:
                        if (node_num,(node_num)+(j-i)+(len(orig_nodes)*time_int_end)) in ten_copy.edges:
                            ten_copy[node_num][(node_num)+(j-i)+(len(orig_nodes)*time_int_end)]['upper'] += math.floor(G[i][j][k]['upper']*percent_cap)
                        else:
                            ten_copy.add_edge(node_num,(node_num)+(j-i)+(len(orig_nodes)*time_int_end),upper = math.floor(G[i][j][k]['upper']*percent_cap), lower = 0)


    ##Case: of a DiGraph (not a multi)
    elif G.is_directed():
        for (i,j) in orig_edges:
            time_int_end = math.ceil((G[i][j]['travel_time']/60)/time_int_size)
            for m in range(0,curr_T-1):
                node_num = (i+1)+(len(orig_nodes)*m)
                if (time_int_end+m < curr_T) and (j not in removed_nodes_mat[time_int_end+m]) and (i not in removed_nodes_mat[m]):                    
                    ### Determine the capacity the edge can have based on distance to fire
                    if (i,j) in edge_dist_mat[m]:
                        if edge_dist_mat[m][(i,j,k)]/time_int_end < lb_percent:
                            percent_cap = 0
                        elif edge_dist_mat[m][(i,j)] >= time_int_end:
                            percent_cap = 1
                        else:
                            percent_cap = edge_dist_mat[m][(i,j)]/time_int_end
                    else:
                        percent_cap = 1
                    if prev_T == 0 or (node_num)+(j-i)+(len(orig_nodes)*time_int_end) in new_nodes:
                        if (node_num,(node_num)+(j-i)+(len(orig_nodes)*time_int_end)) in ten_copy.edges:
                            ten_copy[node_num][(node_num)+(j-i)+(len(orig_nodes)*time_int_end)]['upper'] += math.floor(G[i][j]['upper']*percent_cap)
                        else:
                            ten_copy.add_edge(node_num,(node_num)+(j-i)+(len(orig_nodes)*time_int_end),upper = math.floor(G[i][j]['upper']*percent_cap), lower = 0)
    else:
        raise Exception("Must Input a DiGraph or MultiDiGraph")
    
    end = time.time()
    if output:
        print(f'Time to build WTEN for T = {curr_T-1}: {end-start} seconds')

    return ten_copy

#### Functions Used in Deteremining the Time Horizon for Inital Evaucation Plan
def add_s_t(G,ten, T,**kwargs):
    '''
    Parameters:
    G: NetworkX MultiDigraph of orignal road network
    ten: Networkx DiGraph of time-expanded network

    optional inputs:
    removed_nodes_mat: list of lists of nodes which have been consumed by the fire for each time instance t = 0,..,T; default is empty lists of lists
    verbose: boolean for including pring statemens; default if False

    Returns:
    ten_copy: time expanded network with a super source and sink sink node added
    '''
    start = time.time()
    ten_copy = ten.copy()
    orig_nodes = list(G.nodes)
    ten_nodes = list(ten_copy.nodes)
    removed_nodes_mat = kwargs.get('removed_nodes_mat',[ [] for _ in range(T)])
    output = kwargs.get('verbose',False)

    # FIX: use .get('sup_dem', 0) instead of y['sup_dem'] to TEN
    # nodes that lack the attribute. This can happen when the TEN is built
    # via the "unsafe" fallback in det_num_int (prev_T == curr_T in
    # time_expand_with_removal_dyn leaves some new nodes that may lack sup_dem).
    sup_nodes = [x for x,y in ten_copy.nodes(data=True) if y.get('sup_dem', 0) > 0]
    dem_nodes =[x for x,y in G.nodes(data=True) if y.get('sup_dem', 0) < 0]

    s = 0
    t = max(ten_nodes)+1

    ten_copy.add_node(s,name = f'{s}-{0}',level = 0,sup_dem = 0)
    ten_copy.add_node(t,name = f'{len(orig_nodes)}-{T-1}',level = T-1, sup_dem = 0)

    for i in sup_nodes:
        ten_copy.add_edge(s, i, cost = 0, upper = ten._node[i].get('sup_dem', 0), lower = 0)

    for i in dem_nodes:
        for k in range(T-1):
            added = False
            if i in removed_nodes_mat[k+1]:
                ten_copy.add_edge((i+1) + ((k) * len(orig_nodes)),t, upper = -G._node[i]['sup_dem'], lower = 0)
                added = True
                break;
        if added is False:
            ten_copy.add_edge((i+1) + ((T-1) * len(orig_nodes)),t, upper = -G._node[i]['sup_dem'], lower = 0)

    end = time.time()
    if output:
        print(f'Add Super Source and Sink Time: {end-start} seconds')

    
    
    return ten_copy

def color_max_flow(graph, flow_dict):
    '''
    Parameters:
    graph: NetworkX DiGraph or MultiDiGraph
    flow_dict: dictionary of flow values for the given graph

    Returns:
    Returns G with the added edge attribute "color"
    '''
    edges = graph.edges

    for (i,j) in edges:
        graph[i][j]['color'] = (0,0,0)
        if i in flow_dict:
            if j in flow_dict[i]:
                if flow_dict[i][j] !=0:
                    graph[i][j]['color'] = (1,0,0)
                    
    return graph

# Registro de la expansion del horizonte: una entrada por llamada a det_num_int,
# con la lista de (T, flujo maximo) evaluados. Lo usan los notebooks para graficar M*(T).
HORIZON_LOG = []


def det_num_int(G, pop, fire_orig_radii=None, grid_fire_polygons=None, **kwargs):
    '''
    Parameters:
    G: NetworkX MultiDiGraph
    pop: integer, population of area being evaucated
    fire_orig_radii : list of tuples of the form (lat, long, init_radius) for the circles of the fire polygon at a time t

    optional inputs:
    T: integer, given time horizon t; default is computed as the time of the longest shortest path plus the count of edges in the path
    step_size: integer, step size of increase to time horizon T; default is 1
    verbose: boolean for including print statements; default is Flase
    grid_fire_polygons: MultiPolygon, used as more detailed form of the fire which represents the fire state as grids.

    Returnss:
    ints: integer representing the time horizon T required for inital evaucation plan
    flow_value: integer, value of max flow solution
    flow_dict: dictionary of the flow for edges in the time-expanded network for the max-flow solution
    colored_max_flow_ten: ten whcih contains edge attribute "color"
    full_ten: ten with fire forecast not included for time horizon T
    rmvd_nodes_mat: list of lists of nodes consumed by fire for all time instances t = 0,...,T
    edge_dist_mat: lists of lists of edge distances to fire for all time instances t=0,..,T
    fire_polygon_mat: lists of lists of MultiPoolygons/Polygongs representing the fire for all time instance t=0,..,T
    '''
    T = kwargs.get('T', 0)
    step_size = kwargs.get('step_size', 1)
    time_int_len = kwargs.get('time_int_len', 1)
    output = kwargs.get('verbose', False)
    lb_percent = kwargs.get('lb_percent', 0.2)
    safe_est = kwargs.get('safe_est', True)
    must_pass = kwargs.get("must_pass", None)  # ej: {"source": 280, "via": 50}
    # min_horizon=True: si no se logra evacuar a toda la poblacion, devolver la
    # solucion del MENOR horizonte T que alcanza el maximo flujo observado, en vez
    # de la del horizonte tope.
    min_horizon = kwargs.get("min_horizon", False)
    best = None  # (T, flow_value, flow_dict, s_t_ten) del menor T con el mayor flujo
    _log = {"min_horizon": min_horizon, "history": [], "T_final": None, "stop": None}
    HORIZON_LOG.append(_log)


    dem_nodes =[x for x,y in G.nodes(data=True) if y['sup_dem'] < 0]
    sup_nodes = [x for x,y in G.nodes(data=True) if y['sup_dem'] > 0]
    # shortest_times = []
    # shortest_paths = []
    max_shortest_path_length = -float('inf')
    longest_shortest_path = None
    supply_amt = 0
    demand_amt = 0
    init_T = T
    
    ### determine if problem will have a solution
    start = time.time()
    for i in sup_nodes:
        supply_amt = supply_amt + G._node[i]['sup_dem']
    for j in dem_nodes:
        demand_amt = demand_amt - G._node[j]['sup_dem']
    
    if supply_amt != demand_amt:
        raise Exception("Supply does not equal demand. Please adjust values accordingly.")
        exit()
    elif supply_amt < pop:
        raise Exception("Population is larger than supply. Not possible to evacuate everyone.")
        exit()
    end = time.time()
    if output:
        print(f'Feasability Check Completed: {end-start} seconds') 

    ###Determine minimum count of time horizon by finding the longest time to travel between any of the sources or sinks
    if T==0:
        start = time.time()

        # Iterate over each source
        for source in sup_nodes:
            # Compute the shortest path lengths from the source to all nodes
            shortest_paths_lengths = nx.single_source_dijkstra_path_length(G, source, weight = 'travel_time')
        
            # Iterate over each sink
            for sink in dem_nodes:
                # Check if there is a path from source to sink
                if sink in shortest_paths_lengths:
                    # Get the shortest path length to this sink
                    path_length = shortest_paths_lengths[sink]
                
                    # Update if this is the longest shortest path found so far
                    if path_length > max_shortest_path_length:
                        max_shortest_path_length = path_length
                        # Get the actual path as well
                        longest_shortest_path = nx.shortest_path(G, source=source, target=sink, weight='travel_time')

        end = time.time()
        if output:
            # print(max_shortest_path_length)
            # print(longest_shortest_path)
            print(f'Longest Shortest Path Deteremined: {end-start} seconds')

        ###Determine how many travel times were rounded in creation of TEN
        if not safe_est:
            num_rnd_ints = 0
            for i in range(len(longest_shortest_path)-1):
                edges = G.get_edge_data(longest_shortest_path[i], longest_shortest_path[i+1])
                min_travel_time = min(edge_data['travel_time'] for edge_data in edges.values())
                if min_travel_time != math.ceil(min_travel_time):
                    num_rnd_ints +=1 
        # end = time.time() 
                

    
        if safe_est:
            init_T= math.ceil((((max_shortest_path_length/60))+len(longest_shortest_path))/time_int_len) ###time zero is when num_time_ints = 1
        else:
            init_T= math.ceil((((max_shortest_path_length/60))+num_rnd_ints)/time_int_len) ###time zero is when num_time_ints = 1
        T = init_T
    prev_T = 0

    T_0 = sum([math.ceil(data['travel_time']) for _,_,data in G.edges(data=True)])
    min_cap = min([data['upper'] for _,_,data in G.edges(data=True)])*lb_percent
    max_ints = math.ceil(pop/min_cap)

    ten = nx.DiGraph()
    prev_ten = ten.copy()
    full_ten = nx.DiGraph()
    s_t_ten = nx.DiGraph()
    flow_value = 0
    flow_dict = {}
    rmvd_nodes_mat = []
    edge_dist_mat = []
    fire_polygon_mat = []
    unsafe = False

    while flow_value < pop:

        if grid_fire_polygons is not None:
            rmvd_nodes_mat,edge_dist_mat,fire_polygon_mat = create_fire_mat_from_grids(
                G, grid_fire_polygons, T,
                rmvd_nodes_mat, edge_dist_mat, fire_polygon_mat,
                verbose=output
            )
        else:
            rmvd_nodes_mat,edge_dist_mat,fire_polygon_mat = create_fire_mat(
                G, fire_orig_radii, T,
                rmvd_nodes_mat, edge_dist_mat, fire_polygon_mat,
                verbose=output
            )

        intersection = set(sup_nodes).intersection(set(rmvd_nodes_mat[0]))
        dem_subset = set(dem_nodes).issubset(set(rmvd_nodes_mat[-1]))
        while len(intersection) !=0 and len(sup_nodes) !=0:
            print(f"One or more source nodes has already been engulfed by the fire. These nodes will be removed from consideration.")
            intersection = set(sup_nodes).intersection(set(rmvd_nodes_mat[0]))
            for node in intersection:
                G._node[node]['sup_dem'] = 0
            rmvd_nodes_mat = []
            fire_polygon_mat = []
            sup_nodes = [x for x,y in G.nodes(data=True) if y['sup_dem'] > 0]
            if grid_fire_polygons is not None:
                rmvd_nodes_mat,edge_dist_mat,fire_polygon_mat = create_fire_mat_from_grids(
                    G, grid_fire_polygons, T,
                    rmvd_nodes_mat, edge_dist_mat, fire_polygon_mat,
                    verbose=output
                )
            else:
                rmvd_nodes_mat,edge_dist_mat,fire_polygon_mat = create_fire_mat(
                    G, fire_orig_radii, T,
                    rmvd_nodes_mat, edge_dist_mat, fire_polygon_mat,
                    verbose=output
                )
            intersection = set(sup_nodes).intersection(set(rmvd_nodes_mat[0]))
        if len(intersection) !=0 and len(sup_nodes) ==0:
            print(f"All sources have been consumed by the fire, so evacuation is not possible.")
            break;
        if dem_subset:
            unsafe = True
            print(f"All sinks consumed been consumed by the fire, so population cannot can evacuate within horizon {T}.")
            print(f"Return solution for solution for time horizon {T-step_size}")
            T = T-1

            ten = time_expand_with_removal_dyn(G, prev_ten, time_int_len, prev_T, T, removed_nodes_mat = rmvd_nodes_mat,Distancesance_mat = edge_dist_mat, verbose = output)
            s_t_ten = add_s_t(G, ten, T, removed_nodes_mat = rmvd_nodes_mat, verbose = output)
            if must_pass is not None:
                s_t_ten = enforce_waypoint_for_one_source(
                    G, s_t_ten, T,
                    source_orig=must_pass["source"],
                    via_orig=must_pass["via"],
                    verbose=output
                )
            flow_value, flow_dict = nx.maximum_flow(s_t_ten.copy(), 0, max(list(s_t_ten.copy().nodes)),capacity = 'upper',flow_func = shortest_augmenting_path)
            _log["history"].append((T, float(flow_value)))
            _log["stop"] = "refugios alcanzados por el fuego"
            break;
        ###
        else:
            ten = time_expand_with_removal_dyn(
                G, prev_ten, time_int_len, prev_T, T,
                removed_nodes_mat=rmvd_nodes_mat,
                Distancesance_mat=edge_dist_mat,
                verbose=output
            )
            
            s_t_ten = add_s_t(G, ten, T, removed_nodes_mat=rmvd_nodes_mat, verbose=output)
            
            # Force path through "via" node for 1 source
            if must_pass is not None:
                s_t_ten = enforce_waypoint_for_one_source(
                    G, s_t_ten, T,
                    source_orig=must_pass["source"],
                    via_orig=must_pass["via"],
                    verbose=output
                )
            start = time.time()
            flow_value, flow_dict = nx.maximum_flow(
                s_t_ten.copy(), 0, max(list(s_t_ten.copy().nodes)),
                capacity='upper', flow_func=shortest_augmenting_path
            )
            end = time.time()
            ###
            if output:
                print(f'Time to solve max-flow: {end-start} seconds')
                print('----------------------------------------------------------------------')

            _log["history"].append((T, float(flow_value)))
            # guarda la solucion solo si el flujo aumenta estrictamente
            if min_horizon and (best is None or flow_value > best[1]):
                best = (T, flow_value, flow_dict, s_t_ten.copy())

            # Hard cap: maximum count of evacuation periods = 90.
            if T >= 90:
                print('Maximum time horizon (90) reached')
                _log["stop"] = "horizonte tope (90)"
                break;

            prev_ten = ten.copy()
            prev_T = T
            T +=step_size
            
    if unsafe:
        ints = T
    else:
        ints = T - step_size

    # Criterio de horizonte minimo: si no se evacua a toda la poblacion, se devuelve el menor T
    # que alcanza el flujo maximo observado. Aplica tambien cuando la expansion se detuvo
    # porque el fuego alcanzo los refugios (unsafe): la solucion guardada sigue siendo valida.
    if min_horizon and best is not None and flow_value < pop and best[1] >= flow_value and best[0] < ints:
        T_best, flow_value, flow_dict, s_t_ten = best
        ints = T_best
        if output:
            print(f'min_horizon: se usa T = {T_best} (menor T con flujo maximo {flow_value})')
    if _log["stop"] is None:
        _log["stop"] = "evacuacion completa"
    _log["T_final"] = ints
    _log["flow_final"] = float(flow_value)

    if output:
        print('Construct Evacuated flow Expanded Network')

    # fire-free TEN, for future replanning
    full_ten_temp = time_expand_with_removal_dyn(G, nx.DiGraph(), time_int_len, 0, ints)
    full_ten = add_s_t(G, full_ten_temp, ints-step_size)

    start = time.time()
    colored_max_flow_ten = color_max_flow(s_t_ten, flow_dict)
    end = time.time()
    if output:
        print(f'Time to edges with Flow in WTEN: {end-start} seconds')
    
    return (ints, flow_value, flow_dict, colored_max_flow_ten, full_ten,
            rmvd_nodes_mat, edge_dist_mat, fire_polygon_mat, T_0*max_ints)


# ---------------------------------------------------------------
# 6. Replanning and TEN Update
# ---------------------------------------------------------------

def update_ten(full_ten, G, removed_nodes_mat, edge_dist_mat, time_int_update, T, time_int_size, flow_dict, **kwargs):
    '''
    Parameters:
    full_ten: Networkx DiGraph for time-expanded network with no fire forecast used for construction
    G: Networkx MultiDiGraph of orignal road network
    removed_nodes_mat: lists of lists of nodes which have ben consumed by fire for every time instance t=0,..T
    edge_dist_mat: list of lists of distance of all edges to fire for every time isntance t=0,...T
    time_int_update : integer, time instance when evaucation crews will be able to implement updated evaucation plan
    T: time horizon
    time_int_size: amount of time each time instance represents (ex. a value of 2 means there are 2 minutes between each time instance)
    flow_dict: dictionary of flow for edges in time-expanded network with fire forecast used in construction


    Returns:
    part_ten: a truncated version of full_ten based on when what time instance the inital plan is updated
    '''

    percent_cap = 1
    output = kwargs.get('verbose', False)
    lb_percent = kwargs.get('lb_percent', 0.2)

    start = time.time()

    full_ten_copy = full_ten.copy()
    orig_nodes = list(G.nodes)
    orig_edges = list(G.edges)
    old_start_nodes = np.array(range((len(orig_nodes)*time_int_update)+1))
    t = max(list(full_ten_copy.nodes))

    # El flujo que entra al super-sumidero antes de t* ya llego al refugio y no se
    # hereda como oferta (relevante cuando flow_dict es el plan refinado por la Fase 2,
    # cuyos arribos entran al sumidero en su capa real y no en la capa T-1).
    _int_keys = [k for k in flow_dict if isinstance(k, (int, np.integer))]
    sink_flow = max(_int_keys) if _int_keys else None
    for i in flow_dict:
        for j in flow_dict[i]:
            if j == sink_flow or j not in full_ten_copy:
                continue
            if (i in old_start_nodes) and (j not in old_start_nodes) and (flow_dict[i][j] > 0):
                full_ten_copy._node[j]['sup_dem'] += flow_dict[i][j]
        
    full_ten_copy.remove_nodes_from(old_start_nodes)
    full_ten_copy.remove_node(t)

    part_ten = nx.create_empty_copy(full_ten_copy, with_data = True)

    # FIX: wait arcs added for ALL nodes (not just sup/dem); see same fix
    # in time_expand_with_removal_dyn.
    BIG_CAP_UPDATE = 10**9
    for i in G.nodes:
        sd = G._node[i].get('sup_dem', 0)
        if sd > 0:
            cap_wait = sd
        elif sd < 0:
            cap_wait = -sd
        else:
            cap_wait = BIG_CAP_UPDATE
        for j in range(time_int_update, T-1):
            if i not in removed_nodes_mat[j+1]:
                part_ten.add_edge(
                    (i+1) + (len(orig_nodes)*j),
                    (i+1) + (len(orig_nodes)*(j+1)),
                    upper=cap_wait, lower=0,
                )

    ##Case: of a MultiDiGraph
    if G.is_multigraph():
        for (i,j,k) in orig_edges:
            time_int_end = math.ceil((G[i][j][k]['travel_time']/60)/time_int_size)
            for m in range(time_int_update,T-1):
                node_num = (i+1)+(len(orig_nodes)*m)
                if (time_int_end+m < T) and (j not in removed_nodes_mat[time_int_end+m]) and (i not in removed_nodes_mat[m]):
                    ### Determine the capacity the edge can have based on distance to fire
                    if (i,j,k) in edge_dist_mat[m]:
                        if edge_dist_mat[m][(i,j,k)]/time_int_end < lb_percent:
                            percent_cap = 0
                        elif edge_dist_mat[m][(i,j,k)] >= time_int_end:
                            percent_cap = 1
                        else:
                            percent_cap = edge_dist_mat[m][(i,j,k)]/time_int_end
                    else:
                        percent_cap = 1
                    if (node_num,(node_num)+(j-i)+(len(orig_nodes)*time_int_end)) in part_ten.edges:
                        part_ten[node_num][(node_num)+(j-i)+(len(orig_nodes)*time_int_end)]['upper'] += math.floor(G[i][j][k]['upper']*percent_cap)
                    else:
                        part_ten.add_edge(node_num,(node_num)+(j-i)+(len(orig_nodes)*time_int_end),upper = math.floor(G[i][j][k]['upper']*percent_cap), lower = 0)


    ##Case: of a DiGraph (not a multi)
    elif G.is_directed():
        for (i,j) in orig_edges:
            # print(f'({i},{j},{k})')
            time_int_end = math.ceil((G[i][j]['travel_time']/60)/time_int_size)
            for m in range(time_int_update,T-1):
                node_num = (i+1)+(len(orig_nodes)*m)
                if (time_int_end+m < T) and (j not in removed_nodes_mat[time_int_end+m]) and (i not in removed_nodes_mat[m]):                    
                    ### Determine the capacity the edge can have based on distance to fire
                    if (i,j) in edge_dist_mat[m]:
                        if (i,j) in edge_dist_mat[m]:
                            if edge_dist_mat[m][(i,j)]/time_int_end < lb_percent:
                                percent_cap = 0
                            elif edge_dist_mat[m][(i,j)] >= time_int_end:
                                percent_cap = 1
                            else:
                                percent_cap = edge_dist_mat[m][(i,j)]/time_int_end
                        else:
                            percent_cap = 1

                    if (node_num,(node_num)+(j-i)+(len(orig_nodes)*time_int_end)) in part_ten.edges:
                        part_ten[node_num][(node_num)+(j-i)+(len(orig_nodes)*time_int_end)]['upper'] += math.floor(G[i][j]['upper']*percent_cap)
                    else:
                        part_ten.add_edge(node_num,(node_num)+(j-i)+(len(orig_nodes)*time_int_end),upper = math.floor(G[i][j]['upper']*percent_cap), lower = 0)


    end = time.time()
    if output:
        print(f'Time to build truncated TEN for T = {T-1}: {end -start} seconds')
    return part_ten

def merg_tens(full_ten_s_t, part_ten_s_t):
    '''
    Parameters:
    full_ten_s_t: NetworkX DiGraph of time-expanded network where fire forecast was not used in construction which had a super source and sink added
    part_ten_s_t : NetworkX DiGraph of the truncated time-expanded network for the updated evacuation plan

    Returns:
    Returns: NetworkX DiGraph which is a combination of full_ten_s_t and part_ten_s_t
    '''
    full_ten_copy = full_ten_s_t.copy()
    part_ten_copy = part_ten_s_t.copy()
    
    t = max(list(full_ten_copy.nodes))
    full_ten_copy.remove_edges_from(full_ten_copy.edges(t))
    part_ten_copy.remove_node(0)

    full_ten_copy.remove_edges_from(list(part_ten_copy.edges))
    full_ten_copy.add_edges_from(part_ten_copy.edges(data = True))
    
    return full_ten_copy

def merge_flow_dicts(dict1, dict2):
    '''
    Parameters:
    dict1: flow dictionary for the original evaucation plan
    dict2: flow dictionart for the truncated time-expanded network used for updating the evcuation plan

    Returns:
    merged_dict: dictionary of merged flow dictionaries for updated evaucation plan over entire time-expanded network
    '''
    merged_dict = dict1.copy()  # Create a copy of the first dictionary

    dict_set_1 = set(dict1)
    dict_set_2 = set(dict2)
    updated_nodes = dict_set_1.intersection(dict_set_2)

    # Set values in dict1 to zero if they're not present in dict2
    for node1 in list(updated_nodes):
        edges = dict1[node1]
        for node2, flow in edges.items():
            if node1 in dict2.keys() and node2 in dict2[node1].keys():
                if dict2[node1][node2] is not None:
                    merged_dict[node1][node2] = dict2[node1][node2]
            else:
                merged_dict[node1][node2] = 0
    
    return merged_dict

def evac_update(full_ten_s_t, G, orig_removed_nodes_mat, orig_edge_dist_mat, orig_fire_poly_mat, time_int_update, fire_time_int, T, 
                fire_orig_radii, flow_dict,**kwargs):
    '''
    Parameters:
    full_ten_s_t: NetworkX DiGraph of time-expanded network without fire used in construction
    G: NetworkX MultiDiGraph of oringla road network
    orig_removed_nodes_mat : list of lists of nodes consumed by fire in original evacuation plan for all time instance t=0,..,T
    orig_edge_dist_mat: list of lists of distance from all edges to fire in original evaucation plan for all time instance t=0,..,T
    orig_fire_poly_mat : list of lists of fire polygons used in original evacuation plan for all time instances t=0,...,T
    time_int_update : integer, time instance where evuacation crews can make adjustements for updated plan
    fire_time_int : integer, time isntnace where fire is going to change from that in the original evuacation plan
    T: integer, time horizon
    fire_orig_radii : list of tuples of the form (lat, long, init_radius) for the circles of the fire polygon at a time t
    flow_dict: dictionary of flow for all edges in full_ten_s_t

    optional inputs:
    time_int_size: size of time difference between each time isntance (ex. a value of two means there are 2 minutes between each time instance)

    Returnss:
    part_ten_s_t : NetworkX DiGraph of truncated time-expanded network for updated evacuation plan with super source and sink
    comb_rmvd_nodes_mat: list of lists of nodes consumed by fire for udpated evacuation plan for all time instances t=0,..,T
    comb_edge_dist_mat: list of lists of distance of all edges to fire for udpated evacuation plan for all time instances t=0,..,T
    comb_fire_poly_mat: list of lists of fire polygons used in udpated evacuation plan for all time instances t=0,..,T
    flow_dict_part: dictionary of flow for all edges int part_ten_s_t
    flow_value_part: total flow for max-flow solution on part_ten_s_t
    '''

    time_int_size = kwargs.get('time_int_size', 1)
    step_size = kwargs.get('step_size', 1)
    output = kwargs.get('verbose',False)
    pop = kwargs.get('pop', 1)
    max_T = kwargs.get('max-T', T+1)

    # FIX: dem_nodes referenced in horizon-extension the branch below
    # was never defined Define works while loop it works
    # the 'while flow_value_part < pop' path works.
    dem_nodes =[x for x, y in G.nodes(data=True) if y.get('sup_dem', 0) < 0]

    start = time.time()

    full_ten_copy = full_ten_s_t.copy()

    comb_rmvd_nodes_mat = []
    comb_edge_dist_mat = []
    comb_fire_poly_mat = []

    ### get new predicted fire forecast
    new_rmvd_nodes_mat, new_edge_dist_mat, new_fire_poly_mat = create_fire_mat(G, fire_orig_radii, T, [], [], [],
                                                                              start_time_int = fire_time_int, verbose = output)
    
    ### update fire forecast from original with new predictions
    comb_rmvd_nodes_mat = orig_removed_nodes_mat[:fire_time_int] + new_rmvd_nodes_mat
    comb_edge_dist_mat = orig_edge_dist_mat[:fire_time_int] + new_edge_dist_mat
    comb_fire_poly_mat = orig_fire_poly_mat[:fire_time_int] + new_fire_poly_mat
    
    ### Build updated TEN for replanning
    part_ten = update_ten(full_ten_copy, G, comb_rmvd_nodes_mat, comb_edge_dist_mat, time_int_update, T, time_int_size, flow_dict, verbose = output)

    ### Add super source and and super-sink to ten
    part_ten_s_t = add_s_t(G, part_ten, T, verbose = output)
    ### Solve max-flow on on updated TEN
    start_max = time.time()
    flow_value_part, flow_dict_part = nx.maximum_flow(part_ten_s_t.copy(), 0, max(list(part_ten_s_t.copy().nodes)),capacity = 'upper',
                                                flow_func = shortest_augmenting_path)
    end_max = time.time()

    if flow_value_part < pop:

        prev_ten = part_ten.copy()
        rmvd_nodes_mat = comb_rmvd_nodes_mat
        edge_dist_mat = comb_edge_dist_mat
        fire_polygon_mat = comb_fire_poly_mat

        num_time_ints = T+step_size
        prev_num_time_ints = T
    
        while num_time_ints <= min([max_T,90]):
            dem_subset = set(dem_nodes).issubset(set(comb_rmvd_nodes_mat[-1]))
            if dem_subset:
                unsafe = True
                print(f"All sinks consumed by fire by the fire, population cannot can evacuate within horizon {num_time_ints}.")
                print(f"Return solution for solution for time horizon {num_time_ints-1}")
                num_time_ints = num_time_ints-1

                # FIX: Parameter: time_int_size, (not time_int_len).
                ten = time_expand_with_removal_dyn(G, prev_ten, time_int_size, prev_num_time_ints,num_time_ints, removed_nodes_mat = rmvd_nodes_mat,
                                                   Distancesance_mat = edge_dist_mat)
                s_t_ten = add_s_t(G, ten, num_time_ints, removed_nodes_mat = rmvd_nodes_mat)
                flow_value, flow_dict = nx.maximum_flow(s_t_ten.copy(), 0, max(list(s_t_ten.copy().nodes)),capacity = 'upper',
                                                        flow_func = shortest_augmenting_path)
                break;


            else:
                # FIX: Parameter: time_int_size, (not time_int_len).
                ten = time_expand_with_removal_dyn(G, prev_ten, time_int_size, prev_num_time_ints, num_time_ints, removed_nodes_mat = rmvd_nodes_mat,
                                                   Distancesance_mat = edge_dist_mat)
                s_t_ten = add_s_t(G, ten, num_time_ints, removed_nodes_mat = rmvd_nodes_mat)
                flow_value, flow_dict = nx.maximum_flow(s_t_ten.copy(), 0, max(list(s_t_ten.copy().nodes)),capacity = 'upper',
                                                        flow_func = shortest_augmenting_path)

                prev_ten = ten.copy()
                prev_num_time_ints = num_time_ints
                num_time_ints +=step_size
                # FIX: Parameter: fire_orig_radii ((not fire_origins_radii)).
                rmvd_nodes_mat,edge_dist_mat,fire_polygon_mat = create_fire_mat(G, fire_orig_radii[-1],num_time_ints,
                                                                                rmvd_nodes_mat,edge_dist_mat,fire_polygon_mat)

    end = time.time()

    if output:
        print(f'Time to solve max-flow: {end_max-start_max} seconds')
        print(f'Time to update evaucation plan: {end-start} seconds')
        print('Evacuation Plan Successfully Updated')
    
    return part_ten_s_t, comb_rmvd_nodes_mat, comb_edge_dist_mat, comb_fire_poly_mat, flow_dict_part, flow_value_part, T

#### Function to Covert from Time-Expanded Network Notation to Original Graph Notation
def flow_at_time_int(ten, flow_edges, G, end_time_int, **kwargs):
    '''
    Parameters:
    ten: NetworkX DiGraph for a time-expanded network
    flow_edges: list of edges which have flow in max-flow solution for given ten
    G: NetworkX MultiDiGraph for original raod network
    end_time_int: integer. time instance we plot to for flow in network

    optional input:
    start_time_int: integer. time instance we start to plot for flow in network; default is 1
    interval: boolean, switch to plot flow for an interval of time instances; default is False

    Returnss:
    Returns a list of edges in the original graph notation which had flow which ends at or crosses between the time periods start_time_int and end_time_int
    '''
    start_time_int = kwargs.get('start_time_int',1) 
    interval = kwargs.get('interval',False)
    orig_edges = []
    start_node = (len(G.nodes)*(start_time_int-1))+1
    end_node = (len(G.nodes)*end_time_int)
    start_node_range = list(range(start_node,end_node+1))

    if interval:
        end_node_range = list(range(start_node,max(list(ten.nodes))))
    else:
        end_node_range = list(range((len(G.nodes)*(end_time_int-1)),max(list(ten.nodes))))
    
    for edge in flow_edges:
        if edge[0] in start_node_range and edge[1] in end_node_range:
            orig_edge = []
            for node in edge:
                nodes = [y['name'] for x,y in ten.nodes(data=True) if x == node]
                node_str = nodes[0].split('-')
                orig = int(node_str[0])-1
                orig_edge.append(orig)
            orig_edge = tuple(orig_edge)
            if orig_edge in G.edges:
                orig_edges.append(orig_edge)
            elif (orig_edge[1],orig_edge[0]) in G.edges:
                orig_edges.append((orig_edge[1],orig_edge[0]))
    return orig_edges

def aggregate_edge_flows(G, ten, flow_dict, ignore_holdover=True):
    """
    Aggregate WTEN flow per arc of the original road graph.

    Devuelve:
        flow_map: dict {(orig_u, orig_v): flujo_total_a_lo_largo_del_time}
    """
    flow_map = {}

    for u, nbrs in flow_dict.items():
        for v, f in nbrs.items():
            if f <= 0:
                continue
            if u not in ten.nodes or v not in ten.nodes:
                continue

            name_u = ten.nodes[u].get('name')
            name_v = ten.nodes[v].get('name')
            if name_u is None or name_v is None:
                continue  # super source / sink u otros nodes especiales

            orig_u, lvl_u = parse_wten_node_name(name_u)
            orig_v, lvl_v = parse_wten_node_name(name_v)

            # ignorar edges de permanencia (mismo node en dos times)
            if ignore_holdover and orig_u == orig_v:
                continue

            key = (orig_u, orig_v)
            flow_map[key] = flow_map.get(key, 0) + f

    return flow_map
    
def make_sinks_absorbing(G, verbose=False):
    """
    Hace que los nodes con sup_dem < 0 (sumideros) sean absorbentes:
    elimina todos los edges que salen desde ellos.
    """
    G2 = G.copy()
    dem_nodes = [n for n, d in G2.nodes(data=True) if d.get('sup_dem', 0) < 0]

    to_remove = []
    for v in dem_nodes:
        to_remove.extend(list(G2.out_edges(v, keys=True)))

    G2.remove_edges_from(to_remove)

    if verbose:
        print(f"Removed {len(to_remove)} outgoing edges from {len(dem_nodes)} sink nodes")

    return G2
    
def prune_edges_away_from_sinks(G, tol_seconds=0.0, verbose=False):
    """
    Drop edges that move flow away from the sinks, based on travel_time.

    For each arc (u,v), if dist(v) > dist(u) + tol_seconds, the arc is dropped.
    Distance dist(x) is the minimum time from x to any sink
    (computed on the reverse graph).
    """
    G2 = G.copy()

    # 1) identificar sumideros
    dem_nodes = [n for n, d in G2.nodes(data=True) if d.get('sup_dem', 0) < 0]
    if not dem_nodes:
        if verbose:
            print("No sink nodes (sup_dem < 0) found; nothing pruned.")
        return G2

    # 2) Distance from each node to closest sink (on reversed graph)
    Gr = G2.reverse(copy=True)
    dist_to_sink = nx.multi_source_dijkstra_path_length(
        Gr, dem_nodes, weight='travel_time'
    )

    # 3) drop edges that clearly move away from the sinks
    to_remove = []
    for u, v, k, data in G2.edges(keys=True, data=True):
        if u in dist_to_sink and v in dist_to_sink:
            if dist_to_sink[v] > dist_to_sink[u] + tol_seconds:
                to_remove.append((u, v, k))

    G2.remove_edges_from(to_remove)

    if verbose:
        print(f"Pruned {len(to_remove)} edges that go 'away' from sinks.")

    return G2

def prepare_graph_for_evac(G, tol_seconds=0.0, verbose=False):
    """
    Prepare the graph for evacuation:
    1) Sumideros absorbentes.
    2) Prune edges that move away from the sinks.
    """
    G2 = make_sinks_absorbing(G, verbose=verbose)
    G3 = prune_edges_away_from_sinks(G2, tol_seconds=tol_seconds, verbose=verbose)
    return G3
    
from typing import Optional

def edge_speed_kph(G, u, v) -> Optional[float]:
    """
    Devuelve la velocidad (km/h) del arco u->v en el original graph G.
    - Si existe 'speed_kph', la usa.
    - Si no, calcula velocidad desde length (m) y travel_time (s).
    - Si G es MultiDiGraph, elige el 'key' con menor travel_time (si existe).
    - If u->v does not exist, try v->u (in case the network is reversed).
    """
    # Try reverse direction if not present
    if not G.has_edge(u, v) and G.has_edge(v, u):
        u, v = v, u
    if not G.has_edge(u, v):
        return None

    # MultiDiGraph: elegir el mejor key (menor travel_time)
    if G.is_multigraph():
        keys = list(G[u][v].keys())
        def score(k):
            d = G[u][v][k]
            tt = d.get("travel_time", None)
            return float(tt) if tt is not None else float("inf")
        best_k = min(keys, key=score)
        data = G[u][v][best_k]
    else:
        data = G[u][v]

    spd = data.get("speed_kph", None)
    if spd is not None:
        try:
            return float(spd)
        except Exception:
            pass

    L = data.get("length", None)         # metros
    tt = data.get("travel_time", None)   # segundos
    if L is not None and tt is not None and float(tt) > 0:
        return (float(L) / float(tt)) * 3.6

    return None
    
def animate_evac_and_fire(
    G,
    fire_poly_mat,
    ten,
    flow_dict,
    start_t=0,
    end_t=None,
    cumulative=True,
    ignore_holdover=True,
    max_linewidth=6.0,
    fps=2,
    basemap=True,
    basemap_source=None,
    show_node_labels=False,
    save_path=None,
):
    """
    Animation (matplotlib) of fire progression + evacuation over time.

    Params
    ------
    G : networkx graph (original graph)
    fire_poly_mat : list/dict[time] -> shapely Polygon/MultiPolygon (in the graph CRS)
    ten : WTEN (graph) used for the flow (e.g. ten_s_t_flow)
    flow_dict : flow dictionary returned by det_num_int
    start_t, end_t : rango de times a animar
    cumulative : if True, show cumulative flow up to t; if False, show flow at t only
    ignore_holdover : ignora edges holdover al leer flujos de WTEN
    max_linewidth : maximum line width (visual scale) for edges with most flow
    fps : frames per second (for display and GIF)
    basemap : usar contextily basemap
    basemap_source : proveedor contextily (si None usa CartoDB.Positron)
    show_node_labels : dibuja id de nodes
    save_path : if not None, saves gif/mp4 based on extension (.gif / .mp4)

    Returns
    -------
    anim : matplotlib.animation.FuncAnimation
    fig, ax
    """

    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.collections import LineCollection

    # Pillow solo si guardas GIF
    try:
        from matplotlib.animation import PillowWriter
    except Exception:
        PillowWriter = None

    # --- Geo data (proyectado a WebMercator) ---
    g_nodes = ox.graph_to_gdfs(G, nodes=True, edges=False)
    g_edges = ox.graph_to_gdfs(G, nodes=False, edges=True)

    orig_crs = g_nodes.crs
    nodes_3857 = g_nodes.to_crs(epsg=3857)
    edges_3857 = g_edges.to_crs(epsg=3857).reset_index()  # columnas: u,v,key

    # bounding box
    minx, miny, maxx, maxy = nodes_3857.total_bounds

    # --- times ---
    if end_t is None:
        # intenta inferir
        if isinstance(fire_poly_mat, dict):
            end_t = max(fire_poly_mat.keys())
        else:
            end_t = len(fire_poly_mat) - 1

    times = list(range(int(start_t), int(end_t) + 1))

    # --- Precompute flows per time step (on original-graph edges) ---
    # Use existing function:
    # get_wten_flows(G, ten, flow_dict, time_int=..., ignore_holdover=True, aggregate=True)
    flows_by_t = {}
    for t in times:
        flows = get_wten_flows(
            G, ten, flow_dict,
            time_int=t,
            ignore_holdover=ignore_holdover,
            aggregate=True
        )
        # dict (u,v)->flow
        d = {}
        for _, u, v, f in flows:
            if f == 0:
                continue
            d[(u, v)] = d.get((u, v), 0) + f
        flows_by_t[t] = d

    # --- Mapear cada fila de edges_3857 a su flow ---
    # edges_3857 tiene u,v,key (MultiDiGraph). Para visualizar, tomamos flow del par (u,v) o (v,u).
    U = edges_3857["u"].to_numpy()
    V = edges_3857["v"].to_numpy()

    # Convert geometries to line segments for LineCollection
    segs = []
    for geom in edges_3857.geometry:
        if geom is None:
            segs.append(np.zeros((0, 2)))
            continue
        xs, ys = geom.xy
        segs.append(np.column_stack([xs, ys]))

    # Base plot
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.set_xlim(minx, maxx)
    ax.set_ylim(miny, maxy)

    # calles base (gris)
    edges_3857.plot(ax=ax, linewidth=0.4, alpha=0.35)

    # Collection of lines for flow (red) with adjustable linewidth
    flow_lc = LineCollection(segs, linewidths=np.zeros(len(segs)), alpha=0.85)
    ax.add_collection(flow_lc)

    # optional node labels
    if show_node_labels:
        for node_id, row in nodes_3857.iterrows():
            ax.text(row.geometry.x, row.geometry.y, str(node_id),
                    fontsize=6, ha="center", va="center",
                    color="white",
                    bbox=dict(facecolor="black", alpha=0.45, boxstyle="round,pad=0.15"))

    # basemap
    if basemap:
        if basemap_source is None:
            basemap_source = cx.providers.CartoDB.Positron
        cx.add_basemap(ax, source=basemap_source)

    ax.axis("off")

    # fire patches (drawn and erased between frames)
    fire_patches = []

    def _clear_fire():
        nonlocal fire_patches
        for p in fire_patches:
            try:
                p.remove()
            except Exception:
                pass
        fire_patches = []

    def _draw_fire(geom):
        # geom viene en CRS original; lo proyectamos a 3857
        if geom is None:
            return
        gser = gpd.GeoSeries([geom], crs=orig_crs).to_crs(epsg=3857)
        g = gser.iloc[0]

        # Polygon / MultiPolygon
        if g.geom_type == "Polygon":
            xs, ys = g.exterior.xy
            patch = ax.fill(xs, ys, alpha=0.25)[0]
            fire_patches.append(patch)
        elif g.geom_type == "MultiPolygon":
            for poly in g.geoms:
                xs, ys = poly.exterior.xy
                patch = ax.fill(xs, ys, alpha=0.25)[0]
                fire_patches.append(patch)

    # Escala linewidth: usamos max flow del periodo (cumulative o no)
    def _compute_widths(t):
        # flujo total en t (o acumulado hasta t)
        if cumulative:
            dd = {}
            for tt in times:
                if tt > t: break
                for k, val in flows_by_t[tt].items():
                    dd[k] = dd.get(k, 0) + val
        else:
            dd = flows_by_t[t]

        # max flow for normalization
        maxf = max(dd.values()) if dd else 1.0

        widths = np.zeros(len(segs))
        for idx in range(len(segs)):
            u = int(U[idx]); v = int(V[idx])
            f = dd.get((u, v), dd.get((v, u), 0))
            if f > 0:
                widths[idx] = max_linewidth * (f / maxf)
        return widths

    title = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", ha="left", fontsize=12)

    def update(frame_t):
        _clear_fire()
        geom = fire_poly_mat[frame_t] if not isinstance(fire_poly_mat, dict) else fire_poly_mat.get(frame_t, None)
        _draw_fire(geom)

        widths = _compute_widths(frame_t)
        flow_lc.set_linewidths(widths)

        title.set_text(f"t = {frame_t}  |  {'flujo acumulado' if cumulative else 'flujo del periodo'}")
        return [flow_lc, title] + fire_patches

    anim = FuncAnimation(fig, update, frames=times, interval=int(1000 / max(fps, 1)), blit=False)

    # Guardar si piden
    if save_path is not None:
        if save_path.lower().endswith(".gif"):
            if PillowWriter is None:
                raise RuntimeError("No pude importar PillowWriter. Instala pillow o usa .mp4.")
            anim.save(save_path, writer=PillowWriter(fps=fps))
        else:
            # mp4 (requiere ffmpeg instalado normalmente)
            anim.save(save_path, fps=fps)

    return anim, fig, ax

def play_evac_and_fire_frames(
    G,
    fire_poly_mat,
    ten,
    flow_dict,
    start_t=0,
    end_t=None,
    cumulative=True,
    ignore_holdover=True,
    basemap=True,
    basemap_source=None,
    max_linewidth=6.0,
    pause_seconds=0.4,
    clear_output_each_frame=True,
    show_node_labels=False,
):
    """
    Lightweight "pseudo-animation": redraws the same graph frame-by-frame in Jupyter.
    No embebe frames en HTML (evita el embed_limit).

    Requiere estar corriendo en notebook (IPython).
    """
    import time
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    from IPython.display import display, clear_output

    # Geo data
    g_nodes = ox.graph_to_gdfs(G, nodes=True, edges=False)
    g_edges = ox.graph_to_gdfs(G, nodes=False, edges=True)

    orig_crs = g_nodes.crs
    nodes_3857 = g_nodes.to_crs(epsg=3857)
    edges_3857 = g_edges.to_crs(epsg=3857).reset_index()  # u,v,key

    # times
    if end_t is None:
        if isinstance(fire_poly_mat, dict):
            end_t = max(fire_poly_mat.keys())
        else:
            end_t = len(fire_poly_mat) - 1

    times = list(range(int(start_t), int(end_t) + 1))

    # Precompute flows per time step (original-graph edges)
    flows_by_t = {}
    for t in times:
        flows = get_wten_flows(
            G, ten, flow_dict,
            time_int=t,
            ignore_holdover=ignore_holdover,
            aggregate=True
        )
        d = {}
        for _, u, v, f in flows:
            if f == 0:
                continue
            d[(u, v)] = d.get((u, v), 0) + f
        flows_by_t[t] = d

    # segments
    U = edges_3857["u"].to_numpy()
    V = edges_3857["v"].to_numpy()

    segs = []
    for geom in edges_3857.geometry:
        xs, ys = geom.xy
        segs.append(np.column_stack([xs, ys]))

    # figura fija
    fig, ax = plt.subplots(figsize=(10, 10))
    minx, miny, maxx, maxy = nodes_3857.total_bounds
    ax.set_xlim(minx, maxx)
    ax.set_ylim(miny, maxy)

    edges_3857.plot(ax=ax, linewidth=0.4, alpha=0.35)

    flow_lc = LineCollection(segs, linewidths=np.zeros(len(segs)), alpha=0.85)
    ax.add_collection(flow_lc)

    if show_node_labels:
        for node_id, row in nodes_3857.iterrows():
            ax.text(row.geometry.x, row.geometry.y, str(node_id),
                    fontsize=6, ha="center", va="center",
                    color="white",
                    bbox=dict(facecolor="black", alpha=0.45, boxstyle="round,pad=0.15"))

    if basemap:
        try:
            if basemap_source is None:
                basemap_source = cx.providers.CartoDB.Positron
            cx.add_basemap(ax, source=basemap_source)
        except Exception:
            # si falla basemap (internet, etc), seguimos sin basemap
            pass

    ax.axis("off")
    title = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", ha="left", fontsize=12)

    fire_patches = []

    def clear_fire():
        nonlocal fire_patches
        for p in fire_patches:
            try:
                p.remove()
            except Exception:
                pass
        fire_patches = []

    def draw_fire(t):
        geom = fire_poly_mat[t] if not isinstance(fire_poly_mat, dict) else fire_poly_mat.get(t, None)
        if geom is None:
            return

        gser = gpd.GeoSeries([geom], crs=orig_crs).to_crs(epsg=3857)
        g = gser.iloc[0]

        if g.geom_type == "Polygon":
            xs, ys = g.exterior.xy
            patch = ax.fill(xs, ys, alpha=0.25)[0]
            fire_patches.append(patch)
        elif g.geom_type == "MultiPolygon":
            for poly in g.geoms:
                xs, ys = poly.exterior.xy
                patch = ax.fill(xs, ys, alpha=0.25)[0]
                fire_patches.append(patch)

    def compute_widths(t):
        if cumulative:
            dd = {}
            for tt in times:
                if tt > t: break
                for k, val in flows_by_t[tt].items():
                    dd[k] = dd.get(k, 0) + val
        else:
            dd = flows_by_t[t]

        maxf = max(dd.values()) if dd else 1.0
        widths = np.zeros(len(segs))

        for idx in range(len(segs)):
            u = int(U[idx]); v = int(V[idx])
            f = dd.get((u, v), dd.get((v, u), 0))
            if f > 0:
                widths[idx] = max_linewidth * (f / maxf)
        return widths

    # loop frames
    for t in times:
        if clear_output_each_frame:
            clear_output(wait=True)

        clear_fire()
        draw_fire(t)

        flow_lc.set_linewidths(compute_widths(t))
        title.set_text(f"t = {t}  |  {'flujo acumulado' if cumulative else 'flujo del periodo'}")

        display(fig)
        time.sleep(max(0.0, pause_seconds))

    return fig, ax

