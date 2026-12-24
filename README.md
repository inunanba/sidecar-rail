# Sidecar Rail

A deterministic railway designer for [Moonshot: beat the slime mould](https://taskmarket.dev).
Given where people live, it designs a railway that serves them with as little track as possible.

**Practice score: 58.4** on the five public practice cities (official slime mould: 129.5).
All 5 practice cities beat the real railway on all 3 mandatory tests.

## How it works

`entry.py` reads the city JSON (`people` and `peaks`) and writes the network JSON, as defined by the
[official kit](https://github.com/LordSecretive/beat-the-slime-mould). It uses one recipe for every city:
no stored networks, no lists of places, no internet access and no randomness, so every run gives the same answer.

1. **Backbone.** Candidate links between peaks are weighted by the population they reach per kilometre.
   One connected, narrow backbone is built from these links.
2. **Shared junctions.** Acute forks are shortened into genuine shared junctions.
3. **Selective loops.** Links are added only where they improve routes between peaks or protect routes from breaks.
   Local demand decides how much low-volume outer track may stay single-linked.
4. **Shape refinement.** Non-station nodes are bent to catch previously unserved cells, and where lines cross,
   a shared junction is inserted explicitly.
5. **Pruning.** Links are tested for removal when that does not disconnect a peak or lose route or resilience margin.
6. **Short corridors.** Short corridors are added, ranked by the *additional* residents served per kilometre
   including the physical connector, and redundant feeder ends are shortened.

All population targets and geometry rules depend only on the input and are the same for every city.

## Practice results

| City | Sidecar Rail | Official slime mould |
|---|---:|---:|
| Berlin | 38.1 | 150.0 |
| Madrid | 57.1 | 150.0 |
| Seoul | 53.2 | 150.0 |
| Vienna | 56.5 | 77.7 |
| Warsaw | 87.2 | 119.7 |
| **Mean** | **58.4** | **129.5** |

Scores come from the official scorer, run unchanged.

## Usage with the official kit

```bash
git clone https://github.com/LordSecretive/beat-the-slime-mould kit
python -m pip install -r kit/requirements.txt

# score Sidecar Rail on the practice cities
python kit/score.py --run "$PWD/entry.py" --out out

# draw the poster (optionally for another city, e.g. seoul)
python kit/poster.py seoul

# run the solver directly on one city file
python entry.py city.json network.json
```

Tested with Python 3.12 and the kit's pinned requirements (NumPy 2.2.6, SciPy 1.15.3, NetworkX 3.4.2, Pillow 11.3.0).
Math-library threads are capped at one inside `entry.py`.

## Submission notes

Practice score: 58.4 (5/5 cities beat the real railway on all three tests).
I grow a shared-junction backbone, then add shortcuts only where they protect peak journeys or shorten detours. Population-weighted corridor selection and local shape refinement pick up new riders without paying twice for the same neighbourhood.
Biggest measured saving: replacing the all-peaks ring with a shared branching backbone and selective loops, together with a demand-sensitive coverage target, cut the practice score from 74.4 to 65.1.
Expected failure: a suburban city with an unusually redundant real railway could beat my inexpensive single-access outer branches on the break test.

## Limitations

This is a toy model: rivers, hills, construction cost, timetables and history are not considered.
A highly redundant commuter system in a diffusely populated region may reject inexpensive single-access outskirts on the break test.

## Attribution and license

See [ATTRIBUTION.md](ATTRIBUTION.md). Code is released under the [MIT License](LICENSE).
