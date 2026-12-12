# Final results: test furnaces and the out-of-distribution stress test

Code: `python simulator/final_evaluation.py --final`, run ONCE on 10 December 2026 after everything had been frozen
(commit `aeb960b`; nothing was changed afterwards). Files: `figures/final_runs.csv`, `figures/final_scores.csv`, `figures/final_per_sensor.csv`.
Data: frozen dataset v1. All data is SIMULATED; nothing here has been validated on a real furnace.

Targets: the change since day 0 of skull thickness, 1150 C isotherm distance and remaining wall. R2 is on windows of 60 days from furnaces
never used in training. Networks: mean of 3 seeds (standard deviation in brackets); trained with random sensor masking. "Failed" means that many
of the 3 thermocouples are blank for the whole window, averaged over which ones.

## Test furnaces (30 furnaces from the same ranges as training)
| Failed | Method | Skull R2 | 1150 C R2 | Wall R2 | Impossible predictions | Wall regrowth |
|---|---|---|---|---|---|---|
| 0 | classical | -0.55 | -0.28 | -0.94 | 30% | 11% |
| 0 | data-only network | 0.858 (0.006) | 0.265 (0.137) | 0.244 (0.133) | 27% | 6.7% |
| 0 | physics-informed network | 0.854 (0.014) | 0.328 (0.031) | 0.337 (0.022) | 8% | 3.9% |
| 1 | data-only network | 0.860 (0.010) | 0.301 (0.126) | 0.256 (0.142) | 27% | 6.2% |
| 1 | physics-informed network | 0.861 (0.010) | 0.329 (0.037) | 0.344 (0.037) | 6% | 3.7% |
| 2 | data-only network | 0.850 (0.007) | 0.372 (0.084) | 0.321 (0.100) | 26% | 4.8% |
| 2 | physics-informed network | 0.856 (0.014) | 0.373 (0.029) | 0.370 (0.010) | 3% | 3.3% |

## Out-of-distribution furnaces (20 furnaces with carbon conductivity 38 to 45 W/m.K; training saw 13 to 35)
This is a stress test, not a real carbon grade.

| Failed | Method | Skull R2 | 1150 C R2 | Wall R2 | Impossible predictions | Wall regrowth |
|---|---|---|---|---|---|---|
| 0 | classical | -1.42 | -1.25 | -2.06 | 60% | 30% |
| 0 | data-only network | 0.791 (0.030) | 0.198 (0.031) | 0.096 (0.047) | 29% | 9.1% |
| 0 | physics-informed network | 0.811 (0.016) | 0.292 (0.027) | 0.196 (0.020) | 3% | 4.0% |
| 1 | data-only network | 0.794 (0.044) | 0.212 (0.028) | 0.109 (0.040) | 34% | 8.8% |
| 1 | physics-informed network | 0.814 (0.005) | 0.276 (0.003) | 0.183 (0.006) | 3% | 4.3% |
| 2 | data-only network | 0.805 (0.028) | 0.235 (0.030) | 0.142 (0.039) | 37% | 7.1% |
| 2 | physics-informed network | 0.820 (0.008) | 0.273 (0.015) | 0.187 (0.004) | 4% | 4.2% |

**Later checks changed some of these conclusions: see `docs/findings_followup.md`.**

## What these results support
1. **Neural networks beat the classical method everywhere.** The classical change estimate scores below "no change" on both sets (negative R2),
   and gets worse out of distribution. This is the strongest and clearest result.
2. **The skull is the one target that is estimated well**, at R2 about 0.85 on the test furnaces and 0.8 out of distribution, for both networks.
   The 1150 C distance and the wall are hard (R2 0.2 to 0.4), as the identifiability problem predicted.
3. **The physics-informed network gives far fewer impossible predictions** (3 to 8% against 26 to 37%) and less wall regrowth, on both sets,
   at every number of failed sensors. Accuracy was not sacrificed to get this.
4. **Out of distribution, the physics-informed network scored higher on the 1150 C distance and the wall**, by about 0.1 R2 with
   all sensors working (0.04 to 0.05 with two sensors failed), with seed spreads of 0.02 to 0.05. The direction is the same in all three failure settings and in both targets, but
   it comes from 3 seeds and 20 furnaces, so call it "consistent", not "proven". On the in-distribution test furnaces the same direction
   appears (0.328 against 0.265 and 0.337 against 0.244), but the data-only network's seed spread there (0.13) is larger than the difference.
5. **Sensor failure barely matters on this data.** From 0 to 2 failed sensors neither network gets worse; the data-only network even
   improves on the test 1150 C distance, within its large seed spread. The scope's second success criterion (the physics-informed network loses
   less accuracy when 1 or 2 sensors are masked) is therefore NOT supported: there is little accuracy loss to compare. The explanation from
   Weeks 7 and 8 stands: the three sensors are redundant, and TC3 is the most informative.

## Things to be careful about
- **Validation scores were optimistic.** The 1150 C distance and wall scores are 0.08 to 0.19 lower on the test furnaces than on the
  validation furnaces (for example the data-only wall: 0.42 on validation, 0.24 on test; the physics-informed wall: 0.41 and 0.34). With 30 furnaces per split, this is the size of
  the furnace-to-furnace variation, so any single split should be read loosely.
- Only 3 seeds, and 30 and 20 furnaces. Several differences are about the size of the spread between seeds.
- Failures last the whole window. Short outages in the middle of a window, and the 8 to 21 day outages in the fault model, were not tested separately.
- The classical method is one simple version of the industry approach, not a commercial inversion.
- All furnaces are 1D simulated wall slices with assumed heat capacities, ceramic conductivity and hot-side coefficients (see `parameters.csv`).

## Against the scope (`docs/scope.md`, success criteria)
| Criterion | Outcome |
|---|---|
| Physics-informed model has lower error than the classical inversion and the data-only network on unseen furnaces | Better than the classical method: yes, clearly. Better than the data-only network: similar on the skull, higher on the 1150 C distance and wall in both sets, but within seed noise on the in-distribution test and consistent (not proven) out of distribution. |
| With 1 or 2 thermocouples masked, the physics-informed model loses less accuracy | Not supported: neither network loses much. |
| Everything reproducible with one command | Data and experiments run from scripts (see README). The hash of the dataset is now operating-system independent. |

## What this project does not claim
It has not been validated on a real furnace and has not been reviewed by a domain expert. It is not real-time monitoring: it replays simulated histories.
