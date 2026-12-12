# Follow-up: simpler models, elapsed time and rules applied to outputs

Code: `simulator/followup.py`. Files: `figures/followup_val_*.csv`, `figures/followup_final_*.csv`. All data is SIMULATED.

## Why, and how
This was added after the frozen final evaluation (`docs/findings_final.md`) had been run, to answer three questions:

1. Do ridge regression or boosted trees on a summary of the same 60-day window match the GRU?
2. What changes if every model also gets the number of days since day 0?
3. Can the two physical rules be applied to the outputs instead of the training loss?

The old test sets had already been seen, so **new furnaces** were generated: 30 from the training ranges (seeds 3000 to 3029,
called "fresh") and 20 out of distribution (seeds 4000 to 4019, "fresh_ood"). Models were trained and checked on validation,
saved, and then scored once on the new furnaces. Boosted-tree settings (200 iterations, learning rate 0.05, at least 100
samples per leaf) had been tried once on the old test sets before this run, so only the fresh columns are untouched.
All models use the same random sensor masking. GRU and tree scores are means over 3 seeds.

## Accuracy, all sensors working (R2: skull / 1150 C distance / wall)
| Model | Test (old) | Fresh | Test OOD (old) | Fresh OOD |
|---|---|---|---|---|
| GRU, data only | 0.86 / 0.27 / 0.24 | 0.84 / 0.35 / 0.33 | 0.79 / 0.20 / 0.10 | 0.71 / 0.14 / 0.13 |
| GRU, physics loss | 0.85 / 0.33 / 0.34 | 0.83 / 0.34 / 0.31 | 0.81 / 0.29 / 0.20 | 0.74 / 0.26 / 0.19 |
| GRU, data only, +day | 0.85 / 0.43 / 0.41 | 0.82 / 0.38 / 0.35 | 0.81 / 0.36 / 0.29 | 0.77 / 0.33 / 0.35 |
| GRU, physics loss, +day | 0.86 / 0.43 / 0.44 | 0.82 / 0.34 / 0.31 | 0.81 / 0.39 / 0.30 | 0.76 / 0.40 / 0.37 |
| Boosted trees | 0.84 / 0.36 / 0.34 | 0.79 / 0.38 / 0.37 | 0.74 / 0.25 / 0.16 | 0.68 / 0.21 / 0.18 |
| Boosted trees, +day | 0.85 / 0.48 / 0.47 | 0.80 / 0.43 / 0.41 | 0.75 / 0.35 / 0.27 | 0.68 / 0.33 / 0.33 |
| Ridge, +day | 0.54 / 0.23 / 0.32 | 0.62 / 0.24 / 0.20 | 0.58 / 0.35 / 0.29 | 0.57 / 0.41 / 0.40 |

The two original GRUs reproduce their published test scores.

### Boosted trees (+day) minus physics GRU (+day), 95% interval from resampling furnaces
| Split | Skull | 1150 C distance | Wall |
|---|---|---|---|
| Test (old) | -0.02 (-0.04 to 0.00) | 0.02 (-0.12 to 0.13) | 0.00 (-0.36 to 0.11) |
| Fresh | -0.03 (-0.05 to -0.00) | 0.07 (-0.02 to 0.17) | 0.09 (-0.01 to 0.16) |
| Test OOD (old) | -0.07 (-0.15 to -0.02) | -0.05 (-0.14 to 0.11) | -0.04 (-0.17 to 0.11) |
| Fresh OOD | -0.09 (-0.16 to -0.03) | -0.08 (-0.19 to -0.00) | -0.05 (-0.17 to 0.04) |

## What this supports
1. **Inside the training ranges the GRU is not shown to be better than boosted trees.** On the 1150 C distance and wall the
   trees are level or ahead, with intervals that include zero. The GRU is slightly ahead on the skull.
2. **Outside the training ranges the GRU holds up better**, clearly on the skull. On the other two targets it is ahead,
   but mostly within the noise.
3. **Elapsed days help**, by up to about 0.2 R2 on the 1150 C distance and wall. The gain for the GRU on the fresh in-range
   furnaces is small. This relies on how wear progresses in this simulator and might be weaker in a real furnace.
4. **The physics loss did not improve accuracy on the fresh in-range furnaces.** Its higher scores on the old test set did not
   repeat. Out of distribution it was ahead of data only on both sets.
5. **Fewer impossible predictions does repeat** (27 to 39% down to about 5%, without the day input).

## Rules applied to outputs
Clipping (no negatives, isotherm within wall plus skull) takes impossible predictions to 0% for every model. Skull and wall
scores stay about the same. The 1150 C score moved either way, from 0.05 lower to 0.07 higher. So clipping is a simpler and
more complete fix than the bounds penalty for impossible values.

A running minimum takes wall regrowth to zero but is **not reliable**: it raised wall R2 on the fresh furnaces (data-only GRU
0.33 to 0.40) and lowered it badly on the old test set (0.24 to -0.38). Do not use it as it stands.

## Sensor failure
The earlier finding that losing sensors costs almost nothing did not fully repeat. On the fresh in-range furnaces, going from
0 to 2 failed sensors lowered the physics GRU from 0.34 / 0.31 to 0.27 / 0.24 on the 1150 C distance and wall. Out of
distribution there was no such loss.

## Limits
- Same simulator for training and testing. Nothing here is validated on a real furnace.
- Scores move by around 0.1 between sets of 30 furnaces. Read any single number loosely.
- Impossible-value rates and clipping both use the true day-0 thicknesses (absolute = day 0 + predicted change). In a real
  furnace the day-0 skull is not known.
- The GRU settings were chosen without the day input and were not tuned again with it.

## Re-tuning the GRU with the day input
`simulator/tune_with_day.py` (validation only, 2 seeds, rule fixed in advance: best mean R2, simpler within 0.01) tried five window and size settings with the day input. Mean validation R2 over the three targets: 60/32 0.60, 60/64 0.61, 60/128 0.63, 120/32 0.63, **120/64 0.68** (`figures/tune_with_day.csv`). The 120/64 setting won, but its two seeds disagreed a lot (wall R2 0.66 and 0.53).

`simulator/followup_tuned.py` then scored it on the new furnaces. These had already been scored once, so this is a second look, not an untouched test. On days both windows can score (day 119 onwards, `figures/followup_tuned_scores.csv`):

| R2 skull / 1150 C / wall | Fresh | Fresh OOD |
|---|---|---|
| GRU physics +day, window 120 | 0.84 / 0.37 / 0.34 | 0.70 / 0.30 / 0.26 |
| GRU physics +day, window 60 | 0.82 / 0.34 / 0.30 | 0.76 / 0.38 / 0.34 |
| Boosted trees +day | 0.80 / 0.42 / 0.40 | 0.68 / 0.31 / 0.31 |

The validation gain did not carry over (slightly better in range, worse out of range), so the original window 60, hidden 64 setting was kept and the conclusions above stand.
