# ten-evacuation-c2fk

Two-phase evacuation planning model for wildfire emergencies based on
**time-expanded networks (TEN)** with operational fire information ingested
from the **Cell2Fire+KITRAL (C2F+K)** simulator.

This repository accompanies the master's thesis *"Modelo de evacuación
para la comuna de Portezuelo bajo incendio forestal"* (Universidad de
Chile, FCFM, Departamento de Ingeniería Industrial, 2026). Author:
**Vicente Nicolás Bossa Torrealba**. Advisor: Andrés Weintraub Pohorille.

The thesis PDF is included in [`docs/`](docs/).

---

## What is in this repo

A reproducible, end-to-end pipeline that:

1. **Extracts** a road network from OpenStreetMap via OSMnx for any
   geographic delimiter (city, county, custom polygon).
2. **Ingests** the per-step burned-cell rasters produced by C2F+K (the
   `ForestGridXX.csv` outputs of the Fire2A QGIS plugin).
3. **Projects** the burned cells onto the road graph through a
   *grid → polygon → arc* pipeline, producing the time-varying capacity
   coefficients $\beta_{ij}(t)$ of the LP.
4. **Solves** a two-phase optimization on a time-expanded network:
   - **Phase 1**: dynamic max-flow on the full TEN, returns the maximum
     evacuable population $M^\star$ and a feasible flow.
   - **Phase 2**: min-cost refinement on a reduced TEN whose support is
     the set of nodes used by Phase 1, with $M^\star$ fixed as a hard
     constraint. Penalizes arrival time, number of movement steps, and
     waiting time. Produces an explicit departure/arrival schedule.
5. **Validates** empirically through a two-stage recourse protocol that
   compares an *oracle* plan (perfect future information), a *recourse*
   plan (replanning at a checkpoint $t^\star$), and a *blind* plan
   (rigid execution of the nominal schedule). The contrast between the
   variant **with** Phase 2 and the variant **without** Phase 2 isolates
   the protective effect of the temporal refinement.

The case study is the rural commune of **Portezuelo, Región del Ñuble,
Chile**, with a fictitious population of 20,000 inhabitants distributed
over 10 origin nodes and a single shelter node, exercised under a
nominal/perturbed weather pair designed as an outlier.

---

## Repository layout

```
ten-evacuation-c2fk/
├── src/                            # Python modules
│   ├── evacnx_min_cost_max_flow.py # core pipeline: graph + TEN + max-flow
│   ├── evacnx_mincost_refine.py    # Phase 2 min-cost refinement
│   └── evacnx_recourse.py          # two-stage recourse protocol
├── notebooks/                      # reproduction notebooks
│   ├── recurso.ipynb               # Variant A: max-flow only
│   └── recurso_refinado.ipynb      # Variant B: max-flow + Phase 2
├── data/
│   ├── portezuelo/                 # C2F+K inputs for Portezuelo
│   │   ├── fuels.asc               # KITRAL fuel-type raster (79 × 80, 100 m)
│   │   ├── elevation.asc           # DEM raster
│   │   ├── slope.asc               # slope raster
│   │   ├── saz.asc                 # solar-azimuth raster
│   │   ├── kitral_lookup_table.csv # fuel parameters
│   │   ├── Weather.csv             # nominal weather (S^nom)
│   │   ├── Weather_perturbed.csv   # perturbed weather (S^real)
│   │   └── Ignitions.csv           # ignition cell (Ncell=3159)
│   └── fire_outputs/               # pre-computed C2F+K simulation outputs
│       ├── r1_nominal/Grids/Grids1/   # ForestGrid0..42 under S^nom
│       └── r2_perturbed/Grids/Grids1/ # ForestGrid0..42 under S^real
├── imagenes/                       # figures referenced from the thesis
│   ├── mapa_portezuelo_OD.png
│   ├── arrival_curve_A.png
│   └── arrival_curve_B.png
├── docs/
│   └── tesis.pdf                   # thesis manuscript
├── requirements.txt
├── LICENSE
└── README.md
```

---

## How to reproduce

### 1. Environment

Tested on Python 3.9.13. Recommended setup with a fresh virtual
environment:

```bash
python -m venv .venv
source .venv/bin/activate            # Linux / macOS
.venv\Scripts\activate               # Windows
pip install -r requirements.txt
```

### 2. Run the experiments

The two experiment notebooks are self-contained and read the simulator
output from `data/fire_outputs/` by default:

```bash
cd notebooks
jupyter lab
# then run "recurso.ipynb" and "recurso_refinado.ipynb"
```

Each notebook prints a structured summary at the end (M-metrics,
delta indicators, t50/t90 promptness percentiles, computation times,
hardware info) and writes the figures used in Chapter 4 of the thesis
into `imagenes/`.

Wall-clock runtime on the reference hardware (AMD Ryzen 7 5700U,
16 GB RAM, Windows 10): roughly 7 minutes per notebook.

### 3. Re-run the C2F+K simulator from inputs

If you want to regenerate the fire trajectories from scratch, install
the **Fire2A** QGIS plugin (https://www.fire2a.com/) and load the
inputs in `data/portezuelo/`. The exact CLI parameters used in the
thesis are:

```
--Fire-Period-Length 1
--Weather-Period-Length 10
--fmc 66
--scenario 2
--IgnitionRad 0
--seed 123
```

Replace `Weather.csv` with `Weather_perturbed.csv` to obtain the
perturbed scenario. The expected outputs land in `Grids/Grids1/` and
should be copied into `data/fire_outputs/r1_nominal/` and
`data/fire_outputs/r2_perturbed/` respectively.

---

## Headline empirical result

Under the perturbed scenario tested in Chapter 4 of the thesis (rapid
shift from WS=25 km/h, WD=225° to WS=60 km/h, WD=360° at simulation
minute 120), the two model variants produce diametrically opposite
outcomes:

| Metric                          | Variant A (no Phase 2) | Variant B (Phase 2) |
|---------------------------------|------------------------|---------------------|
| $M^\star_{\text{oracle}}$       | 18,000                 | 18,000              |
| $M^\star_{\text{recurso}}$      | 0                      | 18,000              |
| $M^\star_{\text{ciego}}$        | 0                      | 18,000              |
| $\Delta_U$ (gap to oracle)      | 18,000 (100%)          | 0 (0%)              |
| $t_{50}$ blind (steps of 4 min) | 86                     | 12                  |
| $t_{90}$ blind                  | 89                     | 16                  |
| Stranded mid-route, blind plan  | 18,000 (100%)          | 0 (0%)              |
| Wall-clock total (s)            | 410                    | 416                 |

Variant B with Phase 2 active completes the evacuation by simulated
minute 68, while the *oracle* plan of Variant A only **starts**
delivering at minute 88. That is the central empirical finding of the
thesis: temporal refinement under the nominal forecast produces
evacuation schedules more efficient *under the realized scenario* than
a clairvoyant plan that lacks the refinement. The protective effect
is operationally significant and emerges without explicitly modeling
uncertainty inside the LP.

See Chapter 4 for the full discussion.

---

## Dependencies and licensing

Code in this repository is released under the **MIT License** (see
`LICENSE`). The thesis manuscript in `docs/tesis.pdf` is the author's
academic work and follows the publication policy of the corresponding
program at the Universidad de Chile.

Cell2Fire and KITRAL are independent projects with their own licenses;
the Fire2A QGIS plugin distributes them. Neither is included in this
repository — only the input raster set required to reproduce the case
study.

OpenStreetMap data accessed via OSMnx is licensed under the Open
Database License (ODbL) by the OpenStreetMap contributors.

---

## How to cite

Plain text:

> Bossa Torrealba, V. N. (2026). *Modelo de evacuación para la comuna
> de Portezuelo bajo incendio forestal: una aproximación basada en
> redes expandidas en el tiempo con información integrada del
> simulador Cell2Fire+KITRAL.* Magíster en Gestión de Operaciones,
> Universidad de Chile, FCFM. Available at:
> `https://github.com/<your-username>/ten-evacuation-c2fk`

BibTeX:

```bibtex
@mastersthesis{bossa2026evacnx,
  author       = {Bossa Torrealba, Vicente Nicol{\'a}s},
  title        = {Modelo de evacuaci{\'o}n para la comuna de Portezuelo
                  bajo incendio forestal: una aproximaci{\'o}n basada en
                  redes expandidas en el tiempo con informaci{\'o}n
                  integrada del simulador Cell2Fire+KITRAL},
  school       = {Universidad de Chile, FCFM, Departamento de
                  Ingenier{\'\i}a Industrial},
  year         = {2026},
  type         = {Tesis de Mag{\'\i}ster},
  address      = {Santiago, Chile},
  note         = {Code: \url{https://github.com/<your-username>/ten-evacuation-c2fk}}
}
```

---

## Author and contact

Vicente Nicolás Bossa Torrealba — `vicentebossaofficial@gmail.com`.

The thesis advisor is Prof. Andrés Weintraub Pohorille, FCFM,
Universidad de Chile.

Issues, questions, and contributions are welcome through the GitHub
issue tracker.
