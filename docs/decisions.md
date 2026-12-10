# Decisions and what the results mean (Week 6)

> Written with Claude's assistance. The numbers are from `figures/pinn_scores.csv` and `figures/pinn_runs.csv` (`python simulator/train_pinn.py`,
> validation furnaces, frozen dataset v1: its checksums were verified identical when the data was regenerated on Linux). Re-running on another
> machine or with other library versions can change the last digits.

## What each physics term means

**Impossible-value penalty (`bounds_penalty`).** A hearth cannot have a negative skull, a negative wall, or a negative distance to the
1150 C isotherm, and that isotherm cannot lie beyond the solid material (wall plus skull). The network is never told this, so a
data-only network can output such values. The penalty is zero when all four conditions hold and grows with the square of how far a
prediction breaks them (in units of 10 cm).

**No-regrowth penalty (`no_regrowth_penalty`).** Refractory wear is irreversible: a lining does not get thicker again. For two
windows of the same furnace five days apart, the later predicted wall change must not be larger than the earlier one. Only the wall
is constrained; the skull can grow and melt, and the 1150 C line can move either way.

Both are weak physics: they are true of every real hearth and cost almost nothing to assume, but they do not contain the heat equation.
The physics-informed network here is therefore "constraint-informed", and the report should describe it that way.

## What the results show (validation furnaces, 3 seeds, simulated data)

| Setting | Skull R2 | 1150 C R2 | Wall R2 | Impossible predictions | Wall regrowth |
|---|---|---|---|---|---|
| Data only | 0.818 | 0.423 | 0.412 | 35% | 7.8% |
| No-regrowth term only | 0.823 | 0.423 | 0.413 | 39% | 3.8% |
| Bounds term only | 0.814 | 0.437 | 0.415 | 12% | 7.5% |
| Both terms | 0.818 | 0.416 | 0.429 | 8% | 2.1% |

1. **Accuracy did not improve.** R2 differs by at most about 0.02 between settings, while two seeds of one setting differ by up to
   0.04. Those differences are not evidence of anything.
2. **Physical plausibility improved a lot.** Impossible predictions fell from 35% to 8% of windows and regrowth from 7.8% to 2.1%.
   Each term fixes its own problem; the no-regrowth term alone does not reduce impossible values.
3. **So the claim is limited to this:** the constraints make predictions physically believable without costing accuracy. It is not
   "physics makes the model more accurate".

## Decisions
- The settings (window 60, hidden size 64) were fixed in Week 5 before any physics-informed result existed.
- Test sets were not used. Both networks use the same windows, seeds, optimiser and early stopping (ordinary data loss).
- Violation rates are measured by a separate numpy check (`violation_rates`), not by the training loss.

## Limits
Simulated data only; 3 seeds; the wall remains hard to estimate (R2 about 0.41) because three sensors cannot separate ceramic from carbon.
