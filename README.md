# Beat the Slime Mould: railway designer

`entry.py` reads where people live and draws a short railway that should still beat the city's real one.
One file, no stored places or networks, no internet, and the same answer on every run.

```
python entry.py city.json network.json
```

## How it works

1. **Set 3 targets from the population map alone.**
   - People within 1 km of track: `0.565 + 0.41 x` (share of residents in neighbourhoods over 6,000 people per square km), at most 0.825.
   - Detour: 1.385 over all peaks, 1.40 over the 25 most crowded ones.
   - Track where one break strands a peak: about 3% for a city of 3 million, 1% at 6 million, 0.1% at 11 million. Bigger cities have better meshed railways.
2. **Search.** Simulated annealing on the network itself (slide, bend, merge, fork, rewire and drop tracks), with exact shortest paths and exact break checks. 6 seeds on 2 processors, then a greedy polish. The shortest network that meets the targets wins.

Work is counted in steps, never in seconds.

## Second version

The first version allowed no weak spots at all, held trips to a detour of 1.35, and used 2 seeds.
The targets were set again on 47 cities with the kit's own `city.py`, 11 of them new since the first version.

## Where it can fail

A mid-density city with an unusually dense railway. In our tests on 51 cities that was Frankfurt, Glasgow and Hong Kong.

Runs with the packages in the contest's environment: Python 3.12, numpy, scipy and numba. MIT licence.
