# Week 7 findings: robustness to thermocouple failure

Code: `simulator/sensor_dropout.py`. Tests: `tests/test_sensor_dropout.py` (12 tests).
Validation furnaces only; the test sets have not been used. All data is simulated.

> PRELIMINARY: these numbers come from a cloud run on a regenerated copy of the dataset (its checksums differ from the frozen
> manifest because library versions differ). Re-run `python simulator/sensor_dropout.py` on your own frozen data (10 to 20 minutes),
> then replace the table below with `figures/dropout_scores.csv` before you cite it.

## What was done
Both networks (data only, and with both physics terms) were trained with random sensor masking, as the project rules require for
both: in about half of the training windows 1 or 2 of the 3 thermocouples are blanked for the whole 60-day window. (`train_pinn.py`
does not mask, so it cannot answer the robustness question.) Each trained network was then scored with k = 0, 1, 2 sensors failed,
averaging over which sensors failed. Failures last the whole window, which is harsher than the typical one-day outage in the fault model.

## Results (mean over 3 seeds; standard deviation 0.003 to 0.03)
| Sensors failed | Model | Skull R2 | 1150 C R2 | Wall R2 | Impossible predictions | Regrowth |
|---|---|---|---|---|---|---|
| 0 | data only | 0.822 | 0.450 | 0.423 | 36% | 6.8% |
| 1 | data only | 0.822 | 0.429 | 0.400 | 37% | 5.9% |
| 2 | data only | 0.832 | 0.435 | 0.404 | 38% | 4.5% |
| 0 | both terms | 0.830 | 0.426 | 0.412 | 11% | 3.3% |
| 1 | both terms | 0.827 | 0.404 | 0.400 | 9% | 3.2% |
| 2 | both terms | 0.832 | 0.401 | 0.392 | 6% | 2.7% |

## What this shows
1. **Neither network degrades much.** From 0 to 2 failed sensors, R2 changes by at most 0.025 for either network, which is about the
   size of the seed-to-seed spread. The skull score does not fall at all.
2. **The physics-informed network does not lose less accuracy.** On the 1150 C distance it falls slightly more (0.426 to 0.401) than the
   data-only network (0.450 to 0.435), though within noise. The scope's success criterion 2 (physics-informed loses less accuracy with 1 or
   2 sensors masked) is therefore NOT met on this data.
3. **The physical-plausibility advantage holds under failure.** Impossible predictions stay at 6 to 11% with the constraints against 36 to
   38% without, at every number of failed sensors.

## Likely reason
The three thermocouples sit in one 1D wall and see the same heat flux, so they are strongly correlated and one sensor carries most of what
the network can use. The per-sensor breakdown in `docs/findings_week8.md` supports this: a single sensor is enough, and TC3 alone does as well as all three.

## Not shown
- With all 3 sensors blank the networks give meaningless output (negative R2); they were never trained for it, so it is a floor, not a result.
- Short outages in the middle of a window, and the 8 to 21 day outages in the fault model, are not tested separately.
- The classical baseline is not in this experiment; it is compared in `docs/findings_week8.md`.

## Consequence for the report
Report the negative result plainly: constraints improve plausibility, not accuracy or robustness, on this simulated data. A harder
setting (noisier or less correlated sensors, or a simulator with more sensors per level) might separate the models, but that is a new experiment.
