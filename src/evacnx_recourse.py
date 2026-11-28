"""
evacnx_recourse: Two-Stage Recourse Protocol for Wildfire Evacuation

Extension of `evacnx_min_cost_max_flow` that implements a one-shot recourse
protocol to evaluate the operational value of mid-evacuation replanning when
the meteorological forecast diverges from the realized scenario.

Protocol
--------
Given a pair of fire trajectories produced by Cell2Fire+KITRAL --- one under
the nominal forecast (`beta_nom(t)`) and one under a perturbed reality
(`beta_real(t)`) sharing the same ignition --- and a checkpoint instant
`t* in (0, T)` (default `t* = T/2`), the protocol computes three policies:

  - M_oracle  : evacuation under `beta_real` known from `t = 0`. Not
                operationally implementable (assumes clairvoyance), serves
                as a structural upper bound.
  - M_recurso : execute the nominal plan on `[0, t*)`, then replan from
                `t*` onward with `beta_real`. Implementable.
  - M_ciego   : execute the nominal plan rigidly under `beta_real` for the
                full horizon, no replanning.

Key indicators
--------------
  - Delta_R = M_recurso - M_ciego  : value of the recourse mechanism
                                     (volume gained by replanning at t*).
  - Delta_U = M_oracle  - M_recurso: residual uncertainty
                                     (volume that even the recourse cannot
                                      recover relative to clairvoyance).

Optional Phase 2 refinement
---------------------------
When `refine_min_cost=True` is passed to `recourse_experiment`, each of the
three plans is post-processed by the min-cost refinement of
`evacnx_mincost_refine` before evaluation. The refined plans preserve the
optimal volume of Phase 1 but front-load the departure/arrival schedule.

Public API
----------
  - recourse_experiment    : single (nominal, real) pair, returns a dict
                             with all metrics.
  - run_recourse_batch     : iterate `recourse_experiment` over K pairs.
  - evaluate_blind         : propagate a flow_dict rigidly over the real TEN.
  - evaluate_blind_with_breakdown : variant that also reports stranded /
                             origin-blocked / dead-arc loss accounting.
  - evac_update_from_grids : grid-based variant of evac_update used at the
                             checkpoint of the recourse policy.

Dependencies
------------
  - Functions from `evacnx_min_cost_max_flow` (det_num_int, add_s_t,
    time_expand_with_removal_dyn, create_fire_mat_from_grids, update_ten).
  - `evacnx_mincost_refine` (only when `refine_min_cost=True`).
  - networkx, numpy, pandas (smoke test only).
"""

import time
from collections import defaultdict

import networkx as nx
from networkx.algorithms.flow import shortest_augmenting_path

import evacnx_min_cost_max_flow as _ex_mod
from evacnx_min_cost_max_flow import (
    det_num_int,
    time_expand_with_removal_dyn,
    create_fire_mat_from_grids,
    update_ten,
)


# ---------------------------------------------------------------------------
# Patch 1: robust add_s_t
# ---------------------------------------------------------------------------
# Wraps the upstream `add_s_t` so that any TEN node missing the `sup_dem`
# attribute is back-filled with the value inherited from the original graph,
# following the TEN id convention `ten_node_id = (orig_node + 1) + t * n_orig`.
# This guards against TEN rebuilds that bypass the standard supply/demand
# propagation step.

_orig_add_s_t = _ex_mod.add_s_t


def _patched_add_s_t(G, ten, T, **kwargs):
    n_orig = len(G.nodes)
    for node_id, data in list(ten.nodes(data=True)):
        if 'sup_dem' in data:
            continue
        if isinstance(node_id, int) and node_id > 0:
            orig_node = (node_id - 1) % n_orig
            if 0 <= orig_node < n_orig and orig_node in G.nodes:
                data['sup_dem'] = G._node[orig_node].get('sup_dem', 0)
            else:
                data['sup_dem'] = 0
        else:
            data['sup_dem'] = 0
    return _orig_add_s_t(G, ten, T, **kwargs)


_ex_mod.add_s_t = _patched_add_s_t
add_s_t = _patched_add_s_t


# ---------------------------------------------------------------------------
# Patch 2: numerically-sorted load_forest_grids
# ---------------------------------------------------------------------------
# `glob.glob("ForestGrid*.csv")` returns lexicographic order, which scrambles
# the fire trajectory at every digit-boundary jump (e.g. "ForestGrid19" is
# followed by "ForestGrid2" instead of "ForestGrid20"). This patch replaces
# the loader with one that sorts files by the integer index extracted from
# the filename.

import glob as _glob_mod
import os as _os_mod
import re as _re_mod
import pandas as _pd_mod

_orig_load_forest_grids = _ex_mod.load_forest_grids


def _numeric_grid_index(path):
    m = _re_mod.search(r"ForestGrid(\d+)\.csv$", _os_mod.path.basename(path))
    return int(m.group(1)) if m else -1


def _patched_load_forest_grids(instance_folder):
    """Read ForestGrid*.csv files sorted by numeric index (0, 1, 2, ...)."""
    pattern = _os_mod.path.join(instance_folder, "ForestGrid*.csv")
    files = sorted(_glob_mod.glob(pattern), key=_numeric_grid_index)
    if not files:
        raise FileNotFoundError(
            f"ForestGrid*.csv was not found in {instance_folder}"
        )
    grids = []
    for f in files:
        df = _pd_mod.read_csv(f).apply(_pd_mod.to_numeric)
        grids.append(df)
    nrows, ncols = grids[0].shape
    for g in grids[1:]:
        if g.shape != (nrows, ncols):
            raise ValueError("All ForestGridXX grids must have the same shape")
    return grids


_ex_mod.load_forest_grids = _patched_load_forest_grids
load_forest_grids = _patched_load_forest_grids


# ---------------------------------------------------------------------------
# 1. Blind-execution evaluation
# ---------------------------------------------------------------------------

def _detect_supply_seed(flow_dict_nom):
    """
    Identify supply-side nodes in a flow_dict and return their emission.

    Two flow_dict formats are supported:

      - Max-flow style: a super-source node 0 emits to all origins; only
        node 0 is a supply node.
      - Min-cost (network_simplex) style: no super-source; each origin
        time-0 node is itself a supply (it emits without receiving).

    A supply node is any node that emits positive flow but never appears
    as a successor of any other node (i.e., never receives flow).

    Returns
    -------
    dict
        Mapping {supply_node: total_emission}.
    """
    all_successors = set()
    for u, nbrs in flow_dict_nom.items():
        for v, f in nbrs.items():
            if f and f > 0:
                all_successors.add(v)
    seed = {}
    for u, nbrs in flow_dict_nom.items():
        emit = sum(f for f in nbrs.values() if f and f > 0)
        if emit > 0 and u not in all_successors:
            seed[u] = emit
    return seed


def evaluate_blind(flow_dict_nom, ten_real_s_t, verbose=False):
    """
    Propagate the nominal plan rigidly over a TEN built under the realized
    fire scenario.

    Arcs that exist in the nominal plan but are absent in `ten_real_s_t`
    (i.e., blocked by the real fire trajectory) do not carry flow; the
    flow that would have used them is lost at the upstream node, with no
    re-routing (the plan is executed blindly).

    Handles both max-flow style (super-source = 0) and min-cost (refined)
    style where supply lives at multiple per-origin time-0 nodes.

    Returns
    -------
    float
        Total flow that reaches the super-sink under blind execution.
    """
    sink_nom = max(flow_dict_nom.keys())
    eff_in = defaultdict(float)

    seeds = _detect_supply_seed(flow_dict_nom)
    for u, val in seeds.items():
        eff_in[u] = val
    total_seeded = sum(seeds.values())

    try:
        topo_order = list(nx.topological_sort(ten_real_s_t))
    except nx.NetworkXUnfeasible:
        raise RuntimeError("ten_real_s_t is not a DAG; cannot propagate blind plan.")

    for u in topo_order:
        if u not in flow_dict_nom:
            continue
        planned_out = flow_dict_nom[u]
        total_planned_out = sum(planned_out.values())
        if total_planned_out <= 0:
            continue
        available_in = eff_in[u]
        if available_in <= 0:
            continue

        # If less flow than planned actually arrives at u, scale outflow
        # proportionally rather than overstating it.
        scale = min(1.0, available_in / total_planned_out)

        for v, f_nom in planned_out.items():
            if f_nom <= 0:
                continue
            # Super-sink arc represents reaching the safe zone; treat as
            # always alive irrespective of fire state.
            if v == sink_nom:
                eff_in[sink_nom] += f_nom * scale
                continue
            if ten_real_s_t.has_edge(u, v):
                f_eff = f_nom * scale
                cap = ten_real_s_t[u][v].get("upper", float("inf"))
                f_eff = min(f_eff, cap)
                eff_in[v] += f_eff
            # else: arc blocked under beta_real; flow is lost at u.

    if verbose:
        flow_reached = eff_in[sink_nom]
        flow_lost = total_seeded - flow_reached
        print(f"[blind] total seeded (supply emitted) : {total_seeded:.3f}")
        print(f"[blind] flow reached sink             : {flow_reached:.3f}")
        print(f"[blind] flow lost (no re-routing)     : {flow_lost:.3f}")

    return eff_in[sink_nom]


def blind_arrival_profile(flow_dict_nom, ten_real_s_t, G):
    """
    Same rigid propagation as `evaluate_blind`, but returns the REALIZED
    arrivals at the destination nodes per time step: {t: flow}.

    An arrival at step t is flow that traverses, under beta_real, a movement
    arc ending at a copy (d, t) of a destination node d.
    """
    n_orig = len(G.nodes)
    dest = {n for n, d in G.nodes(data=True) if d.get("sup_dem", 0) < 0}
    sink_nom = max(flow_dict_nom.keys())
    eff_in = defaultdict(float)
    for u, val in _detect_supply_seed(flow_dict_nom).items():
        eff_in[u] = val
    arrivals = defaultdict(float)

    def _split(node):
        try:
            k = int(node) - 1
        except (TypeError, ValueError):
            return None, None
        return k // n_orig, k % n_orig

    for u in nx.topological_sort(ten_real_s_t):
        if u not in flow_dict_nom:
            continue
        planned_out = flow_dict_nom[u]
        tot = sum(planned_out.values())
        if tot <= 0 or eff_in[u] <= 0:
            continue
        scale = min(1.0, eff_in[u] / tot)
        _, o_u = _split(u) if u not in (0, sink_nom) else (None, None)
        for v, f_nom in planned_out.items():
            if f_nom <= 0:
                continue
            if v == sink_nom:
                eff_in[sink_nom] += f_nom * scale
                continue
            if ten_real_s_t.has_edge(u, v):
                f_eff = min(f_nom * scale, ten_real_s_t[u][v].get("upper", float("inf")))
                eff_in[v] += f_eff
                t_v, o_v = _split(v)
                if o_v in dest and o_u is not None and o_u != o_v:
                    arrivals[int(t_v)] += f_eff
    return dict(arrivals)


def evaluate_blind_with_breakdown(flow_dict_nom, ten_real_s_t, G, verbose=False):
    """
    Variant of `evaluate_blind` that also reports a loss breakdown.

    Returns a dict with:

      - M_blind                  : total flow reaching the sink.
      - M_departed_origins       : flow that left origins via at least one
                                   alive arc.
      - M_departed_not_arrived   : flow that left origins but got stranded
                                   in transit.
      - M_origin_blocked         : flow lost on origin->first-step arcs that
                                   were blocked under the real fire.
      - M_lost_at_dead_arc_total : total flow lost over all dead arcs.

    The standard `evaluate_blind` is equivalent to the M_blind value here.
    """
    sink_nom = max(flow_dict_nom.keys())

    n_orig = len(G.nodes)
    origin_t0_ids = set()
    for orig_node, data in G.nodes(data=True):
        if data.get('sup_dem', 0) > 0:
            origin_t0_ids.add((orig_node + 1) + 0 * n_orig)

    eff_in = defaultdict(float)
    seeds = _detect_supply_seed(flow_dict_nom)
    for u, val in seeds.items():
        eff_in[u] = val
    total_seeded = sum(seeds.values())

    flow_lost_at_dead_arc = 0.0
    flow_lost_origin_block = 0.0
    flow_departed_origins = 0.0

    try:
        topo_order = list(nx.topological_sort(ten_real_s_t))
    except nx.NetworkXUnfeasible:
        raise RuntimeError("ten_real_s_t is not a DAG")

    for u in topo_order:
        if u not in flow_dict_nom:
            continue
        planned_out = flow_dict_nom[u]
        total_planned_out = sum(planned_out.values())
        if total_planned_out <= 0:
            continue
        available_in = eff_in[u]
        if available_in <= 0:
            continue

        scale = min(1.0, available_in / total_planned_out)
        u_is_origin = (u in origin_t0_ids)

        for v, f_nom in planned_out.items():
            if f_nom <= 0:
                continue
            if v == sink_nom:
                eff_in[sink_nom] += f_nom * scale
                continue
            if ten_real_s_t.has_edge(u, v):
                cap = ten_real_s_t[u][v].get("upper", float("inf"))
                f_eff = min(f_nom * scale, cap)
                eff_in[v] += f_eff
                if u_is_origin:
                    flow_departed_origins += f_eff
            else:
                lost = f_nom * scale
                flow_lost_at_dead_arc += lost
                if u_is_origin:
                    flow_lost_origin_block += lost

    M_blind = eff_in[sink_nom]
    M_departed_not_arrived = flow_departed_origins - M_blind
    if M_departed_not_arrived < 0:
        # Numerical noise or sink reached via intermediate paths.
        M_departed_not_arrived = 0.0

    breakdown = {
        "M_blind": M_blind,
        "M_departed_origins": flow_departed_origins,
        "M_departed_not_arrived": M_departed_not_arrived,
        "M_origin_blocked": flow_lost_origin_block,
        "M_lost_at_dead_arc_total": flow_lost_at_dead_arc,
    }

    if verbose:
        denom = max(1.0, total_seeded)
        print(f"[blind breakdown] total intended evacuation : {total_seeded:10.2f}")
        print(f"  reached sink                              : {M_blind:10.2f}  ({100*M_blind/denom:.1f}%)")
        print(f"  departed origins, stranded mid-route      : {M_departed_not_arrived:10.2f}  ({100*M_departed_not_arrived/denom:.1f}%)")
        print(f"  blocked at origin (never departed)        : {flow_lost_origin_block:10.2f}  ({100*flow_lost_origin_block/denom:.1f}%)")
        print(f"  total lost at dead arcs                   : {flow_lost_at_dead_arc:10.2f}")

    return breakdown


# ---------------------------------------------------------------------------
# 2. Grid-based variant of evac_update (used at the checkpoint)
# ---------------------------------------------------------------------------

def evac_update_from_grids(full_ten_s_t, G,
                           orig_removed_nodes_mat, orig_edge_dist_mat,
                           orig_fire_poly_mat,
                           time_int_update, fire_time_int, T,
                           grid_fire_polygons_real, flow_dict,
                           time_int_size=1, verbose=False):
    """
    Grid-based replanning at the checkpoint t*.

    Builds the post-checkpoint fire matrices from `grid_fire_polygons_real`
    via `create_fire_mat_from_grids`, splices them with the nominal fire
    matrices up to `fire_time_int`, truncates the TEN from `time_int_update`
    onward, and re-solves max-flow on the resulting partial network.

    Notes
    -----
    Horizon extension is intentionally not implemented here; if the partial
    re-solve exhausts the nominal horizon T, the routine returns the partial
    flow as-is. Horizon extension is left to a future hardening pass.

    Parameters
    ----------
    full_ten_s_t : networkx.DiGraph
        Full TEN built under beta_nom, with super-source/sink already added.
    G : networkx.MultiDiGraph
        Original road graph.
    orig_removed_nodes_mat, orig_edge_dist_mat, orig_fire_poly_mat
        Fire matrices computed under beta_nom.
    time_int_update : int
        Time step at which to truncate the TEN (the checkpoint t*).
    fire_time_int : int
        Time step at which to splice nominal -> real fire matrices.
    T : int
        Nominal horizon.
    grid_fire_polygons_real : list of pandas.DataFrame
        C2F+K binary grids for the realized scenario.
    flow_dict : dict
        Flow dictionary from the nominal max-flow, used as initial
        supply/demand on surviving nodes after truncation.

    Returns
    -------
    tuple
        (part_ten_s_t, comb_rmvd, comb_edge_dist, comb_poly,
         flow_dict_part, flow_value_part, T)
    """
    t_start = time.time()

    # 1) Fire matrices under the real scenario, starting at fire_time_int.
    new_rmvd, new_edge_dist, new_poly = create_fire_mat_from_grids(
        G, grid_fire_polygons_real, T, [], [], [],
        start_time_int=fire_time_int, verbose=verbose,
    )

    # 2) Splice: nominal fire up to fire_time_int, real fire afterwards.
    comb_rmvd = orig_removed_nodes_mat[:fire_time_int] + new_rmvd
    comb_edge_dist = orig_edge_dist_mat[:fire_time_int] + new_edge_dist
    comb_poly = orig_fire_poly_mat[:fire_time_int] + new_poly

    # 3) Truncate the TEN from time_int_update onward, inheriting
    #    pre-checkpoint flow as supply/demand on surviving nodes.
    part_ten = update_ten(
        full_ten_s_t.copy(), G,
        comb_rmvd, comb_edge_dist,
        time_int_update, T, time_int_size, flow_dict,
        verbose=verbose,
    )

    # 4) Add super-source/sink and solve max-flow on the partial TEN.
    part_ten_s_t = add_s_t(G, part_ten, T,
                           removed_nodes_mat=comb_rmvd, verbose=verbose)
    flow_value_part, flow_dict_part = nx.maximum_flow(
        part_ten_s_t.copy(), 0, max(list(part_ten_s_t.copy().nodes)),
        capacity="upper", flow_func=shortest_augmenting_path,
    )

    if verbose:
        print(f"[evac_update_from_grids] partial max-flow = {flow_value_part:.3f}")
        print(f"[evac_update_from_grids] elapsed: {time.time()-t_start:.2f}s")

    return (part_ten_s_t, comb_rmvd, comb_edge_dist, comb_poly,
            flow_dict_part, flow_value_part, T)


# ---------------------------------------------------------------------------
# 3. Single-pair recourse experiment
# ---------------------------------------------------------------------------

def _translate_sink_in_flow(flow_dict, old_sink, new_sink):
    """
    Replace `old_sink` (e.g. the string 'SNK' produced by the min-cost
    refinement) with `new_sink` (an integer) as both a key and a successor
    in a flow_dict, so the flow can be consumed by code expecting integer
    node ids.
    """
    if old_sink == new_sink:
        return dict(flow_dict)
    out = {}
    for u, nbrs in flow_dict.items():
        u_new = new_sink if u == old_sink else u
        nbrs_new = {(new_sink if v == old_sink else v): f for v, f in nbrs.items()}
        out[u_new] = nbrs_new
    return out


def _total_to_sink(flow_dict, sink):
    """Return the sum of flow into `sink` across all predecessors."""
    return sum(
        nbrs[sink]
        for u, nbrs in flow_dict.items()
        if sink in nbrs and nbrs[sink]
    )


def recourse_experiment(G, pop, grids_nom, grids_real,
                        t_star_frac=0.5,
                        time_int_len=1, step_size=1, lb_percent=0.2,
                        safe_est=True, verbose=False,
                        refine_min_cost=False,
                        refine_weights=None,
                        min_horizon=False,
                        t_star_override=None):
    """
    Run the three planning policies for a single (nominal, real) pair.

    Parameters
    ----------
    G : networkx.MultiDiGraph
        Road network with `sup_dem` attribute on each node.
    pop : int
        Total population to evacuate.
    grids_nom : list of pandas.DataFrame
        Binary fire grids under the nominal forecast.
    grids_real : list of pandas.DataFrame
        Binary fire grids under the realized trajectory.
    t_star_frac : float, default 0.5
        Fraction of the nominal horizon T used as the checkpoint.
    time_int_len, step_size, lb_percent, safe_est
        Forwarded to `det_num_int`.
    refine_min_cost : bool, default False
        If True, run Phase 2 (min-cost refinement) on each plan and use
        the refined nominal plan for the blind / pre-checkpoint
        evaluation. The blind execution then exhibits early evacuation,
        which is what would be deployed operationally.
    refine_weights : evacnx_mincost_refine.CostWeights, optional
        Weights for the min-cost refinement; defaults are used if None.
    min_horizon : bool, default False
        Forwarded to `det_num_int`: if the full population cannot be
        evacuated, keep the smallest horizon T that reaches the maximum flow.
    t_star_override : int, optional
        Fixed checkpoint (in steps). If None, t* = round(t_star_frac * T_nominal).

    Returns
    -------
    dict
        Metrics and auxiliary artifacts. When `refine_min_cost=True`,
        also includes M_*_refined keys and the refined flow_dicts.
    """
    # --- Mode A: Oracle. Plan with full knowledge of the real scenario. ---
    if verbose:
        print("[oracle] solving with beta_real known from t=0 ...")
    (T_oracle, M_oracle, flow_oracle, ten_oracle_processed, _,
     _, _, _, _) = det_num_int(
        G, pop, grid_fire_polygons=grids_real,
        time_int_len=time_int_len, step_size=step_size,
        lb_percent=lb_percent, safe_est=safe_est, verbose=verbose,
        min_horizon=min_horizon,
    )

    # --- Mode B: Nominal. Plan with beta_nom. ---
    if verbose:
        print("[nominal] solving with beta_nom ...")
    (T_nominal, M_nominal, flow_nominal, ten_nominal_processed, full_ten_nom_bare,
     rmvd_nom, edge_dist_nom, poly_nom, _) = det_num_int(
        G, pop, grid_fire_polygons=grids_nom,
        time_int_len=time_int_len, step_size=step_size,
        lb_percent=lb_percent, safe_est=safe_est, verbose=verbose,
        min_horizon=min_horizon,
    )

    # Checkpoint instant (integer steps).
    t_star = (t_star_override if t_star_override is not None
              else max(1, int(round(t_star_frac * T_nominal))))

    # --- Mode C: Build the TEN under beta_real (used for blind and recurso). ---
    if verbose:
        print("[ciego] building TEN under beta_real and evaluating blind ...")
    rmvd_real, edge_dist_real, poly_real = create_fire_mat_from_grids(
        G, grids_real, T_nominal, [], [], [], verbose=verbose,
    )
    ten_real = time_expand_with_removal_dyn(
        G, nx.DiGraph(), time_int_len, 0, T_nominal,
        removed_nodes_mat=rmvd_real, edge_distance_mat=edge_dist_real,
        verbose=verbose,
    )
    ten_real_s_t = add_s_t(G, ten_real, T_nominal,
                           removed_nodes_mat=rmvd_real, verbose=verbose)

    # Si hay Fase 2, el plan nominal que se ejecuta es el refinado; el recurso
    # hereda en t* las posiciones de ESE plan (no las del plan de Fase 1 sin refinar).
    flow_nominal_used = flow_nominal
    if refine_min_cost:
        import evacnx_mincost_refine as _mcr
        weights = refine_weights if refine_weights is not None else _mcr.CostWeights()
        sink_n_orig = max(flow_nominal.keys())
        _, _, _, cost_n, flow_n_ref = _mcr.refine_solution_to_min_cost(
            ten_nominal_processed, flow_nominal, weights=weights, verbose=verbose,
        )
        flow_nominal_ref = _translate_sink_in_flow(flow_n_ref, 'SNK', sink_n_orig)
        flow_nominal_used = flow_nominal_ref

    # --- Mode D: Recurso. Replan at t_star using beta_real from t_star on. ---
    # The truncated TEN inherits supply/demand from the nominal max-flow plan.
    # If refine_min_cost=True, the refined nominal is used downstream to
    # evaluate the blind / pre-checkpoint execution of the same plan.
    if verbose:
        print(f"[recurso] replanning at t*={t_star} ...")
    (part_ten_s_t, comb_rmvd, comb_edge, comb_poly,
     flow_recurso_part, M_recurso_part, T_recurso) = evac_update_from_grids(
        full_ten_s_t=add_s_t(G, full_ten_nom_bare, T_nominal, verbose=verbose),
        G=G,
        orig_removed_nodes_mat=rmvd_nom,
        orig_edge_dist_mat=edge_dist_nom,
        orig_fire_poly_mat=poly_nom,
        time_int_update=t_star,
        fire_time_int=t_star,
        T=T_nominal,
        grid_fire_polygons_real=grids_real,
        flow_dict=flow_nominal_used,
        time_int_size=time_int_len,
        verbose=verbose,
    )

    # --- Optional Phase 2 (min-cost refinement) on each plan. ---
    flow_oracle_used = flow_oracle
    flow_recurso_part_used = flow_recurso_part
    refined_artifacts = {}

    if refine_min_cost:
        if verbose:
            print("[refine] running Phase 2 min-cost on the three plans ...")
        sink_o_orig = max(flow_oracle.keys())
        _, _, _, cost_o, flow_o_ref = _mcr.refine_solution_to_min_cost(
            ten_oracle_processed, flow_oracle, weights=weights, verbose=verbose,
        )
        flow_oracle_ref = _translate_sink_in_flow(flow_o_ref, 'SNK', sink_o_orig)

        sink_r_orig = max(flow_recurso_part.keys())
        try:
            _, _, _, cost_r, flow_r_ref = _mcr.refine_solution_to_min_cost(
                part_ten_s_t, flow_recurso_part, weights=weights, verbose=verbose,
            )
            flow_recurso_part_ref = _translate_sink_in_flow(flow_r_ref, 'SNK', sink_r_orig)
        except ValueError as _e:
            # p.ej. sin flujo despues de t* (nada que replanificar): se usa el plan sin refinar
            print(f"[refine] parte post-t* sin refinar: {_e}")
            cost_r, flow_recurso_part_ref = None, flow_recurso_part

        flow_oracle_used = flow_oracle_ref
        flow_recurso_part_used = flow_recurso_part_ref

        refined_artifacts = {
            "flow_oracle_refined": flow_oracle_ref,
            "flow_nominal_refined": flow_nominal_ref,
            "flow_recurso_part_refined": flow_recurso_part_ref,
            "cost_oracle_refined": cost_o,
            "cost_nominal_refined": cost_n,
            "cost_recurso_part_refined": cost_r,
        }

    # --- Evaluation under beta_real. ---
    M_ciego = evaluate_blind(flow_nominal_used, ten_real_s_t, verbose=verbose)
    M_pre_checkpoint = _evaluate_blind_prefix(
        flow_nominal_used, ten_real_s_t, t_star, G, verbose=verbose,
    )

    blind_breakdown = evaluate_blind_with_breakdown(
        flow_nominal_used, ten_real_s_t, G, verbose=verbose,
    )

    # M_recurso = pre-checkpoint contribution from the nominal plan under
    # beta_real, plus post-checkpoint from the (possibly refined) recurso plan.
    sink_r = max(flow_recurso_part_used.keys()) if flow_recurso_part_used else None
    if sink_r is not None and isinstance(sink_r, int):
        M_recurso_part_eff = _total_to_sink(flow_recurso_part_used, sink_r)
    else:
        M_recurso_part_eff = M_recurso_part

    M_recurso_total = M_pre_checkpoint + M_recurso_part_eff

    # M_oracle effective volume (recomputed defensively after refinement;
    # it should not change because Phase 2 fixes the volume by construction).
    sink_o = max(flow_oracle_used.keys()) if flow_oracle_used else None
    if sink_o is not None and isinstance(sink_o, int):
        M_oracle_eff = _total_to_sink(flow_oracle_used, sink_o)
    else:
        M_oracle_eff = M_oracle

    # Realized arrivals of the blind plan under beta_real, per step.
    try:
        arribos_ciego_real = blind_arrival_profile(flow_nominal_used, ten_real_s_t, G)
    except Exception as _e:  # never break the experiment because of a diagnostic
        arribos_ciego_real = {"error": str(_e)}

    result = {
        "arribos_ciego_real": arribos_ciego_real,
        "M_oracle": M_oracle_eff,
        "M_nominal_on_nominal": M_nominal,
        "M_recurso": M_recurso_total,
        "M_recurso_part_post": M_recurso_part_eff,
        "M_pre_checkpoint_under_real": M_pre_checkpoint,
        "M_ciego": M_ciego,
        "M_ciego_departed_origins": blind_breakdown["M_departed_origins"],
        "M_ciego_stranded": blind_breakdown["M_departed_not_arrived"],
        "M_ciego_origin_blocked": blind_breakdown["M_origin_blocked"],
        "M_ciego_total_dead_arc_loss": blind_breakdown["M_lost_at_dead_arc_total"],
        "T_oracle": T_oracle,
        "T_nominal": T_nominal,
        "T_recurso": T_recurso,
        "t_star": t_star,
        "flow_oracle": flow_oracle_used,
        "flow_nominal": flow_nominal_used,
        "flow_recurso_part": flow_recurso_part_used,
        "refine_min_cost": bool(refine_min_cost),
    }
    result.update(refined_artifacts)
    return result


def _evaluate_blind_prefix(flow_dict_nom, ten_real_s_t, t_star_steps,
                           G, verbose=False):
    """
    Compute how much flow from the nominal plan reaches the super-sink
    before the checkpoint t* under beta_real.

    A flow contribution counts toward the pre-checkpoint volume if and
    only if it enters the super-sink from a TEN node with time index
    `t_u < t_star_steps` (lo que llega en t* lo cuenta la red parcial).
    """
    n_orig = len(G.nodes)
    sink_nom = max(flow_dict_nom.keys())

    eff_in = defaultdict(float)
    seeds = _detect_supply_seed(flow_dict_nom)
    for u, val in seeds.items():
        eff_in[u] = val

    topo_order = list(nx.topological_sort(ten_real_s_t))
    for u in topo_order:
        if u not in flow_dict_nom:
            continue
        planned_out = flow_dict_nom[u]
        total_planned_out = sum(planned_out.values())
        if total_planned_out <= 0 or eff_in[u] <= 0:
            continue
        scale = min(1.0, eff_in[u] / total_planned_out)
        for v, f_nom in planned_out.items():
            if f_nom <= 0:
                continue
            if v == sink_nom:
                eff_in[sink_nom] += f_nom * scale
                continue
            if ten_real_s_t.has_edge(u, v):
                f_eff = f_nom * scale
                cap = ten_real_s_t[u][v].get("upper", float("inf"))
                f_eff = min(f_eff, cap)
                eff_in[v] += f_eff

    # Sum only flow entering the sink from a TEN node with time index <= t*.
    pre = 0.0
    for u, nbrs in flow_dict_nom.items():
        if sink_nom not in nbrs or nbrs[sink_nom] <= 0:
            continue
        if u == 0 or u == sink_nom:
            continue
        t_u = (u - 1) // n_orig
        # Estrictamente antes de t*. Lo que llega al refugio justo en la capa t*
        # se hereda como oferta en la red parcial y lo cuenta la replanificacion.
        if t_u < t_star_steps:
            planned_out_u = flow_dict_nom[u]
            total_out_u = sum(planned_out_u.values())
            scale_u = (min(1.0, eff_in[u] / total_out_u)
                       if total_out_u > 0 else 0.0)
            pre += nbrs[sink_nom] * scale_u

    if verbose:
        print(f"[prefix] flow delivered before t*={t_star_steps}: {pre:.3f}")

    return pre


# ---------------------------------------------------------------------------
# 4. Batch orchestrator over K scenario pairs
# ---------------------------------------------------------------------------

def run_recourse_batch(G, pop, pair_list, t_star_frac=0.5, verbose=False,
                       **kwargs):
    """
    Run `recourse_experiment` over K (nominal, real) pairs and return the
    list of result dicts (each with an extra `pair_id` key).

    Parameters
    ----------
    pair_list : list of (grids_nom, grids_real) tuples.
    """
    results = []
    for k, (grids_nom, grids_real) in enumerate(pair_list):
        if verbose:
            print(f"\n=== pair {k+1}/{len(pair_list)} ===")
        res = recourse_experiment(
            G, pop, grids_nom, grids_real,
            t_star_frac=t_star_frac, verbose=verbose, **kwargs,
        )
        res["pair_id"] = k
        results.append(res)
    return results


# ---------------------------------------------------------------------------
# 5. Synthetic smoke test
# ---------------------------------------------------------------------------

def _synthetic_smoke_test():
    """
    Self-consistency check that does not require Cell2Fire+KITRAL data.

    Builds a 3x3 toy road grid with one corner as supply and the opposite
    corner as demand, two synthetic fire trajectories (nominal sweeping
    from one diagonal, real advancing faster on the middle row), and runs
    the single-pair experiment.

    Verifies the monotone order  M_ciego <= M_recurso <= M_oracle.
    """
    import pandas as pd

    # 3x3 grid of 9 nodes, undirected-as-directed.
    G = nx.MultiDiGraph()
    pos_to_id = {}
    for i in range(3):
        for j in range(3):
            nid = i * 3 + j
            pos_to_id[(i, j)] = nid
            if (i, j) == (0, 0):
                sup_dem = 10
            elif (i, j) == (2, 2):
                sup_dem = -10
            else:
                sup_dem = 0
            G.add_node(nid, sup_dem=sup_dem, x=j, y=-i)
    for i in range(3):
        for j in range(3):
            u = pos_to_id[(i, j)]
            for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                ni, nj = i + di, j + dj
                if 0 <= ni < 3 and 0 <= nj < 3:
                    v = pos_to_id[(ni, nj)]
                    G.add_edge(u, v, travel_time=60.0, upper=5, key=0)

    grids_nom = [
        pd.DataFrame([[0, 0, 0], [0, 0, 0], [0, 0, 0]]),
        pd.DataFrame([[1, 0, 0], [0, 0, 0], [0, 0, 0]]),
        pd.DataFrame([[1, 1, 0], [1, 0, 0], [0, 0, 0]]),
        pd.DataFrame([[1, 1, 1], [1, 1, 0], [1, 0, 0]]),
    ]
    grids_real = [
        pd.DataFrame([[0, 0, 0], [0, 0, 0], [0, 0, 0]]),
        pd.DataFrame([[0, 0, 0], [1, 1, 0], [0, 0, 0]]),
        pd.DataFrame([[0, 0, 0], [1, 1, 1], [0, 0, 0]]),
        pd.DataFrame([[1, 0, 0], [1, 1, 1], [1, 0, 0]]),
    ]

    print("[smoke] running recourse_experiment on 3x3 synthetic ...")
    res = recourse_experiment(
        G, pop=10, grids_nom=grids_nom, grids_real=grids_real,
        t_star_frac=0.5, time_int_len=1, step_size=1,
        safe_est=True, verbose=True,
    )

    print("\n[smoke] Results:")
    for k in ["M_oracle", "M_recurso", "M_recurso_part_post",
              "M_pre_checkpoint_under_real", "M_ciego",
              "T_oracle", "T_nominal", "T_recurso", "t_star"]:
        print(f"  {k:32s} = {res[k]}")

    assert res["M_ciego"] <= res["M_recurso"] + 1e-6, "Expected M_ciego <= M_recurso."
    assert res["M_recurso"] <= res["M_oracle"] + 1e-6, "Expected M_recurso <= M_oracle."
    print("\n[smoke] Monotonicity check passed.")


if __name__ == "__main__":
    _synthetic_smoke_test()
