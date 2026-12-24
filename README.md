# Beat the Slime Mould: railway designer

`entry.py` reads where people live and draws a short railway that should still beat the city's real one.
One file, no stored places or networks, no internet, and the same answer on every run.

```
python entry.py city.json network.json
```

## How it works

1. **Set the targets from the population map alone.**
   - People within 1 km of track: `0.565 + 0.41 x` (share of residents in neighbourhoods over 6,000 people per square km), up to a limit of about 0.75 near the tropics and 0.82 in northern Europe.
   - Detour: 1.385, down to 1.35 in the biggest cities.
   - Track where one break strands a peak: more in small cities and nearer the equator, from 10% down to almost none.
   - Distance from the equator is read from the width of the map's own cells. No place is looked up.
2. **Weigh the peaks.** Only peaks near a real station count, and nobody tells us which. Each peak gets odds from its crowd, its distance to the centre and the latitude, and detours and weak spots are weighed by those odds.
3. **Search.** Simulated annealing on the network itself (slide, bend, merge, fork, rewire and drop tracks), with exact shortest paths and exact break checks. 6 seeds on 2 processors, then a greedy polish. The shortest network that meets the targets wins.

Work is counted in steps, never in seconds. A city takes about 2.5 minutes on a desktop computer.

## Versions

| Version | Practice score | Average over 51 cities |
|---|---|---|
| 2 | 59.3 | 87.7 |
| 3 | 57.0 | 84.5 |

The 51 cities were made with the kit's `city.py` and scored with short searches. The rules were set on the same cities, so expect a little worse elsewhere.

## Where it can fail

- A mid-density city with an unusually dense railway: Frankfurt, Glasgow and Hong Kong miss the people test.
- A big city with very little railway: Rio and Bangkok need more track than the real one has.

Runs with the packages in the contest's environment: Python 3.12, numpy, scipy and numba. MIT licence.
