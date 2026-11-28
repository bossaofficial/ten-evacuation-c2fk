# ten-evacuation-c2fk

Two-phase evacuation planning model for wildfire emergencies based on
**time-expanded networks (TEN)** with fire information ingested from the
**Cell2Fire+KITRAL (C2F+K)** simulator.

This repository accompanies the thesis *"Optimización de evacuaciones en
redes viales bajo incendios forestales dinámicos mediante modelos de flujo
en redes expandidas en el tiempo integrados con simulación de incendios"*
(Magíster en Gestión de Operaciones and Ingeniería Civil Industrial,
Universidad de Chile, FCFM, Departamento de Ingeniería Industrial, 2026).
Author: **Vicente Nicolás Bossa Torrealba**. Advisor: Andrés Weintraub
Pohorille.

The thesis PDF is included in [`docs/`](docs/).

---

## What is in this repo

A reproducible, end-to-end pipeline that:

1. **Extracts** a road network from OpenStreetMap via OSMnx.
2. **Ingests** the burned-cell rasters produced by C2F+K (the
   `ForestGridXX.csv` outputs of the Fire2A QGIS plugin).
3. **Projects** the burned cells onto the road graph through a
   *grid → polygon → arc* pipeline, producing the time-varying
   availability coefficients $\beta_{ij}(t)$ of the LP.
4. **Solves** a two-phase optimization on a time-expanded network:
   - **Phase 1**: dynamic max-flow (Borgwardt et al., 2024) on the full
     TEN. The horizon $T$ is expanded iteratively, and the solution is
     returned with the **minimum-horizon criterion**: when the full demand
     cannot be evacuated, Phase 1 returns the smallest explored horizon
     that reaches the maximum evacuable volume
     $\bar M = \max_T M^\star(T)$, instead of the last explored horizon.
     This follows the quickest-flow logic (Fleischer & Skutella, 2007),
     coincides with the original stopping rule when full evacuation is
     feasible, never reduces the evacuated volume, and bounds how late the
     plan can schedule departures and arrivals.
   - **Phase 2**: min-cost refinement on a reduced TEN whose support is the
     set of nodes used by Phase 1, with $M^\star$ fixed as a hard
     constraint. Penalizes arrival time, movement steps and waiting time,
     and produces an explicit departure/arrival schedule.
5. **Validates** empirically through a two-stage recourse protocol that
   compares an *oracle* plan (perfect information of the realized fire), a
   *recourse* plan (replanning at a common checkpoint $t^\star = 14$) and a
   *blind* plan (rigid execution of the forecast plan), across a **2 × 2
   factorial design** that crosses the horizon criterion with Phase 2.

The case study is the rural commune of **Portezuelo, Región del Ñuble,
Chile**: a fictitious stress instance with 20,000 vehicles (≈ 50,000
people at 2.5 people per vehicle) spread over 10 origin nodes and a single
shelter node, under a forecast/perturbed weather pair designed as an
outlier (wind shift at step 12).

---

## Repository layout

```
ten-evacuation-c2fk/
├── src/                              # Python modules
│   ├── evacnx_min_cost_max_flow.py   # graph + TEN + Phase 1 (horizon criterion)
│   ├── evacnx_mincost_refine.py      # Phase 2 min-cost refinement
│   ├── evacnx_recourse.py            # two-stage recourse protocol
│   └── reporte.py                    # metrics, figures and reports
├── notebooks/
│   └── experimento_portezuelo.ipynb  # full Chapter 4 experiment (A0, A1, B0, B1 + Annex C)
├── resultados/                       # outputs written by the notebook
│   ├── datos/                        # solved experiments (.pkl), reused on re-runs
│   ├── metricas/                     # CSV tables and run parameters
│   ├── figuras/                      # figures used in Chapter 4 and Annex C
│   ├── animaciones/                  # per-variant animations (HTML player, GIF) and A0 vs B1 video
│   └── informe/                      # full report (HTML and PDF)
├── data/
│   ├── portezuelo/                   # C2F+K inputs for Portezuelo
│   │   ├── fuels.asc, elevation.asc, slope.asc, saz.asc
│   │   ├── kitral_lookup_table.csv
│   │   ├── Weather.csv               # forecast weather (S^nom)
│   │   ├── Weather_perturbed.csv     # realized weather (S^real)
│   │   └── Ignitions.csv             # ignition cell (Ncell=3159)
│   └── fire_outputs/                 # pre-computed C2F+K outputs
│       ├── r1_nominal/Grids/Grids1/      # ForestGrid0..42 under S^nom
│       └── r2_perturbed/Grids/Grids1/    # ForestGrid0..42 under S^real
├── docs/
│   └── tesis.pdf                     # thesis manuscript
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Experimental design

| Variant | Phase 1 horizon criterion | Phase 2 | Role |
|---------|---------------------------|---------|------|
| A0 | last explored horizon ("tope") | no  | baseline (Borgwardt et al., 2024) |
| A1 | minimum horizon               | no  | isolates the horizon criterion |
| B0 | last explored horizon         | yes | isolates Phase 2 |
| B1 | minimum horizon               | yes | proposed model |

All three policies of a variant share its horizon criterion and Phase 2
setting. The checkpoint $t^\star = 14$ is common to all variants and comes
right after the realized fire departs from the forecast (step 13). Annex C
of the thesis reports A0 and B0 with $t^\star = T_{\text{nom}}/2$.

---

## Headline result

Vehicles reaching the shelter under the realized (perturbed) scenario
(Table 4.2 of the thesis; steps of 4 minutes):

| Metric                                  | A0        | A1      | B0      | B1      |
|-----------------------------------------|-----------|---------|---------|---------|
| Horizon $T_{\text{nom}}$ / $T_{\text{oracle}}$ (steps) | 89 / 38 | 18 / 18 | 89 / 38 | 18 / 18 |
| $M^\star_{\text{oracle}}$               | 18,000    | 18,000  | 18,000  | 18,000  |
| $M^\star_{\text{recurso}}$              | 9,519     | 18,000  | 18,000  | 18,000  |
| $M^\star_{\text{ciego}}$ (blind)        | 0         | 18,000  | 18,000  | 18,000  |
| $\Delta_U$ (gap to oracle)              | 8,481     | 0       | 0       | 0       |
| Plan arrivals, first / last step        | 79 / 89   | 7 / 17  | 7 / 17  | 7 / 17  |
| Evacuated before the wind shift (t ≤ 12) | 0 (0%)   | 6,270 (35%) | 11,038 (61%) | 11,038 (61%) |
| Mean arrival of the plan (min)          | 340.9     | 52.9    | 46.8    | 46.8    |
| Wall-clock time (s)                     | 520       | 297     | 483     | 285     |

- The baseline fails: with a horizon of 89 steps, Phase 1 schedules all
  arrivals between steps 79 and 89, after the realized fire has already
  reached the shelter (around step 38). All 18,000 vehicles leave their
  origins and are stranded en route.
- Either component alone recovers the 18,000 feasible vehicles, matching
  the oracle. The minimum horizon removes late schedules from the set of
  optima; Phase 2 picks the earliest schedule among them.
- Combined (B1), they deliver 61% of the volume before the wind shift
  with about 40% less computation than the long-horizon variant.
- Robustness comes from promptness: the prompt plans finish at step 17
  (68 min), and up to that step the realized and forecast fires differ by
  at most 40 burned cells.

The 18,000 ceiling (not 20,000) is a property of the instance: origin 233
has no route to the shelter that stays open long enough, not even for the
oracle.

---

## How to reproduce

### 1. Environment

Tested on Python 3.9.13 (Windows 10, AMD Ryzen 7 5700U, 16 GB RAM):

```bash
python -m venv .venv
source .venv/bin/activate            # Linux / macOS
.venv\Scripts\activate               # Windows
pip install -r requirements.txt
```

### 2. Run the experiment

```bash
cd notebooks
jupyter lab
# open and run "experimento_portezuelo.ipynb" from top to bottom
```

The notebook reads the simulator outputs from `data/fire_outputs/` and
writes everything into `resultados/`. Solved experiments are cached in
`resultados/datos/`; with the cache present, a full run only rebuilds
tables, figures, animations and reports (typically under 20 minutes,
mostly the animations). Set `RECALCULAR = True` in the first cell to re-solve every
variant (about 5–9 minutes per variant on the reference hardware).

### 3. Re-run the C2F+K simulator from inputs

To regenerate the fire trajectories from scratch, install the **Fire2A**
QGIS plugin (https://www.fire2a.com/) and load the inputs in
`data/portezuelo/`. CLI parameters used in the thesis:

```
--Fire-Period-Length 1
--Weather-Period-Length 10
--fmc 66
--scenario 2
--IgnitionRad 0
--seed 123
```

Replace `Weather.csv` with `Weather_perturbed.csv` to obtain the perturbed
scenario. Copy the outputs of `Grids/Grids1/` into
`data/fire_outputs/r1_nominal/` and `data/fire_outputs/r2_perturbed/`.

The simulator writes one grid per 10-minute weather period, and each
4-minute step of the TEN uses one grid, so the fire advances 2.5 times
faster in the model than in the simulation (a conservative assumption
for evacuation; see Section 3.2.3 of the thesis).

---

## Dependencies and licensing

Code in this repository is released under the **MIT License** (see
`LICENSE`). The thesis manuscript in `docs/tesis.pdf` is the author's
academic work and follows the publication policy of the Universidad de
Chile.

Cell2Fire and KITRAL are independent projects with their own licenses;
the Fire2A QGIS plugin distributes them. Neither is included in this
repository — only the input raster set required to reproduce the case
study.

OpenStreetMap data accessed via OSMnx is licensed under the Open
Database License (ODbL) by the OpenStreetMap contributors.

---

## How to cite

Plain text:

> Bossa Torrealba, V. N. (2026). *Optimización de evacuaciones en redes
> viales bajo incendios forestales dinámicos mediante modelos de flujo en
> redes expandidas en el tiempo integrados con simulación de incendios.*
> Tesis de Magíster en Gestión de Operaciones, Universidad de Chile, FCFM.
> Available at: `https://github.com/bossaofficial/ten-evacuation-c2fk`

BibTeX:

```bibtex
@mastersthesis{bossa2026evacnx,
  author       = {Bossa Torrealba, Vicente Nicol{\'a}s},
  title        = {Optimizaci{\'o}n de evacuaciones en redes viales bajo
                  incendios forestales din{\'a}micos mediante modelos de
                  flujo en redes expandidas en el tiempo integrados con
                  simulaci{\'o}n de incendios},
  school       = {Universidad de Chile, FCFM, Departamento de
                  Ingenier{\'\i}a Industrial},
  year         = {2026},
  type         = {Tesis de Mag{\'\i}ster},
  address      = {Santiago, Chile},
  note         = {Code: \url{https://github.com/bossaofficial/ten-evacuation-c2fk}}
}
```

---

## Author and contact

Vicente Nicolás Bossa Torrealba — `vicentebossaofficial@gmail.com`.

The thesis advisor is Prof. Andrés Weintraub Pohorille, FCFM,
Universidad de Chile.

Issues, questions, and contributions are welcome through the GitHub
issue tracker.
