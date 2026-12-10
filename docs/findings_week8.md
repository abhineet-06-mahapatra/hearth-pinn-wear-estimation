# Week 8 findings: classical baseline, which sensor matters, and the plan for the one-shot test run

Code: `simulator/final_evaluation.py`. Tests: `tests/test_final_evaluation.py` (9 tests).
Validation furnaces only. The test sets (`test.csv`, `test_ood.csv`) have NOT been used.

> PRELIMINARY: numbers come from a cloud run on a regenerated copy of the dataset (checksums differ from the frozen manifest because
> library versions differ). Re-run `python simulator/final_evaluation.py` on your own data and replace the tables with
> `figures/week8_val_scores.csv` and `figures/week8_val_per_sensor.csv` before citing them.

## How the three methods are compared
All three estimate the same thing: the change since day 0 of skull, 1150 C distance and wall, on the same 60-day windows. The networks
are those of Week 7 (trained with random sensor masking). The classical method (straight-line extrapolation from TC1 and TC3, plus four
fitted numbers) gives an absolute value from one day's readings, so its change is "estimate from today minus estimate from the
furnace's reference readings (median of its first 10 days)". It uses no labels. If TC1 or TC3 is out it predicts zero change; its skull
estimate is a constant, so its skull change is zero.

Checks that the classical numbers are right: its absolute scores on validation furnaces reproduce Week 4 (wall 0.162, 1150 C 0.300), and an
independent pandas calculation of its change estimates agrees exactly with the function used here.

## Result 1: the classical method is poor at tracking change
| Sensors failed | Method | Skull R2 | 1150 C R2 | Wall R2 |
|---|---|---|---|---|
| 0 | classical | -0.71 | -0.67 | -1.21 |
| 0 | data-only network | 0.82 | 0.45 | 0.42 |
| 0 | physics-informed network | 0.83 | 0.43 | 0.41 |
| 2 | classical (predicts zero change) | -0.71 | -0.07 | -0.37 |
| 2 | data-only network | 0.83 | 0.44 | 0.40 |
| 2 | physics-informed network | 0.83 | 0.40 | 0.39 |

Both networks beat the classical method by a wide margin. The classical change estimate is worse than "no change" (the k = 2 row is exactly
the zero predictor): its wall-change estimate has a correlation of -0.12 with the truth. Reason, consistent with Week 4: skull growth and
flow-regime swings move the readings by tens to hundreds of degrees, and a method that reads the readings as wear takes them for wear, while
real wear moves a reading by only 6 to 26 C per 100 mm. This is the clearest result of the project so far: the neural networks, with a
60-day memory, do much better than the single-day classical method on this simulated data. (The skull R2 of -0.71 for "no change" is
negative because the skull does change on average; zero is not the mean.)

## Result 2: the sensors are not equally informative
Mean over 3 seeds, which sensors are lost (the data-only network; the physics-informed network behaves the same way):

| Sensor(s) left | Wall R2 | 1150 C R2 | Skull R2 |
|---|---|---|---|
| all three | 0.42 | 0.45 | 0.82 |
| TC3 only (0.6 m) | 0.45 | 0.47 | 0.83 |
| TC2 only | 0.44 | 0.45 | 0.83 |
| TC1 only (0.2 m) | 0.33 | 0.38 | 0.84 |

A single sensor is enough for the networks on this data, and TC3 alone does as well as all three. TC1, nearest the cold face, is the weakest:
wall R2 0.33 against 0.45 with TC3 alone (a gap larger than the seed-to-seed spread of about 0.02). This supports the redundancy idea from Week 7,
and shows it is not symmetric. The skull score does not depend on which sensor is left.

## What this means for the report
- Claims the data support: neural networks beat the classical method; constraints reduce impossible predictions; neither network loses much
  accuracy when 1 or 2 of 3 sensors fail; TC1 is the least useful sensor.
- Claims the data do not support: that the physics-informed network is more accurate or more robust than the data-only one.
- Why robustness is hard to show here: three sensors in one 1D wall are highly redundant. The simulator with more, less correlated sensors would be a better test.

## The one-shot test run (do this last, once)
1. Freeze everything: models, settings, loss weights, experiment code. No more changes.
2. Run `python simulator/final_evaluation.py --final` on your frozen data. It adds `test.csv` and `test_ood.csv`, writes `figures/final_*.csv`, and
   refuses to run again (`--again` overrides it, at the price of the test sets no longer being untouched).
3. Report whatever it says. `test_ood.csv` has carbon conductivity of 38 to 45 W/m.K against 13 to 35 in training: a stress test, not a real grade.
   Expect lower scores there; the question is whether the physics-informed network falls less.

## Limits
Simulated data; 3 seeds; whole-window failures only; the classical method is one simple version of the industry approach, not a commercial inversion.
