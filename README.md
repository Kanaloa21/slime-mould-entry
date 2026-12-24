# Beat the Slime Mould - Railway Network Optimizer

Single-file, deterministic railway network designer (`entry.py`) for the Beat the Slime Mould challenge.

## Overview

`entry.py` reads only `people` (1 km grid cells with population counts) and `peaks` (up to 50 local population maxima) and outputs a compact, connected railway graph (`nodes`, `links`, `peaks`) that minimizes total track length while beating real urban rail networks on three metrics:

1. **Population coverage (`people_near`)**: Adaptive urban-density target derived solely from each city's spatial population distribution (fraction of residents living in neighborhoods exceeding 6,000 people per square km within a 2 km radius), avoiding over-building in sprawling cities while staying safe in rail-dense metros.
2. **Directness (`mean_detour`)**: Enforced simultaneously across all peaks (`<= 1.35`) and the densest 25-peak urban core (`<= 1.37`) via exact hub-graph elimination shortest paths.
3. **Resilience (`cut_off_share`)**: Exact 2-edge-connectivity across all peaks (`cut_off_share == 0.0000`), ensuring no single track break strands any counted peak while non-peak coverage spurs add zero cut-off penalty.

## Method

- Initializes a compact Gabriel + MST backbone over peaks and greedy high-density spots.
- Runs fixed-step, fixed-seed Numba-compiled simulated annealing across 2 independent seeds in parallel (counting steps only, never wall-clock time, for exact determinism) with incremental spatial-grid coverage updates, core-change caching, periodic crossing planarization (`weld`), and 13 geometric/topological moves (node slides, Weiszfeld Steiner pulls, bends, straightenings, rewirings, 2-edge swaps, branches, T-junctions, merges, and forks).
- Finishes with a deterministic greedy polish pass (edge pruning, bend contraction, neighbor fusion, and multi-scale local coordinate descent).

## Usage

```bash
python entry.py city.json network.json
```

With the evaluation kit (`https://github.com/LordSecretive/beat-the-slime-mould`):

```bash
python score.py --run entry.py
```

## Dependencies

Standard competition environment only (Python 3.12, `numpy`, `scipy`, `numba`).
