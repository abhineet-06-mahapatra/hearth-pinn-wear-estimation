# Week 12: does a heat-conduction loss help?

Written with Claude's help. Numbers are from `figures/residual_*.csv` and `figures/identifiability.csv`.

## The question

Until now the "physics" in the network was two inequality rules: thicknesses can't be negative and the wall can't grow back. The title of the project says
physics-informed, so I added a term that uses the heat equation itself. The network proposes the skull, the 1150 °C distance and the wall, plus the things the
thermocouples do not tell it (ceramic thickness and five material and boundary values, each kept inside the range in `parameters.csv`). A steady
heat-conduction model, written in PyTorch (`simulator/heat_residual.py`), turns those into thermocouple readings and into the temperature at the proposed 1150 °C
distance. The loss is the gap between that and what was measured. It is zero when some physically admissible set of parameters explains the readings.

It reproduces the simulator's own readings to about 3 to 5 °C when given the true values, and 16 tests check it (`tests/test_heat_residual.py`).

Two things to test:

1. Does adding it to the rule-based network improve accuracy?
2. Does it help when wear labels are scarce? A physics term needs only the readings and the day-0 thickness, so furnaces without labels can still train the network
   through it. Real furnaces have few wear labels, so this is the case where it should matter most.

## Step 1: what the heat equation can and cannot tell the network

For 100 validation windows I asked: if the network proposed a wrong value (the other two correct), could some admissible set of parameters still make the residual
zero? If yes, the residual cannot correct that error (`simulator/identifiability_check.py`).

![Which wrong proposals the residual can rule out](../figures/identifiability.png)

| Error in the proposal | Windows where the residual cannot see it |
|---|---|
| Skull 5 cm too thick | 92% |
| Skull 10 cm too thick | 64% |
| Skull 20 cm too thick | 13% |
| Wall 10 cm too thick | 89% |
| Wall 20 cm too thick | 10% |
| 1150 °C distance 10 cm too short | 85% |
| 1150 °C distance 20 cm too short | 2% |

The residual rules out errors of about 20 cm and misses errors of 10 cm or less. The reason is that the thermocouples fix mainly the heat flux and the gradient in the carbon,
and a wall change of 10 cm moves the total thermal resistance by only 2 to 10%, less than the allowed range of the film coefficient and the conductivities.
This is the identifiability limit from Week 4 seen from the physics side, and it said in advance that the residual would not fix the wall.
(Errors in the other direction, such as a negative wall change, mostly make the proposal impossible, which the bounds penalty already handles. Those cases are left out of the plot.)

## Step 2: loss weight (validation furnaces only)

I tried a weight from 0.001 to 1.0, one seed, all labels (`figures/residual_tune.csv`). Best mean R² over the three targets: 0.003 for the residual alone and 0.01 for
rules plus residual. Both are inside the grid, not at an edge. Larger weights made impossible predictions much worse (above 0.1 the residual alone gave 90%).
Because I chose the weight on seed 0 of the same validation furnaces that the main study uses, the validation numbers below are slightly optimistic for the residual.
That is why the real check is the next step.

## Step 3: main study on validation furnaces

Four losses × three label shares × three seeds. R² of the change since day 0, mean (standard deviation over seeds):

| Labels | Loss | Skull | 1150 °C | Wall | Impossible |
|---|---|---|---|---|---|
| 100% | data only | 0.821 (0.007) | 0.464 (0.035) | 0.425 (0.021) | 36% |
| | rules | 0.829 (0.002) | 0.439 (0.036) | 0.436 (0.045) | 11% |
| | residual | 0.836 (0.008) | 0.486 (0.007) | 0.443 (0.005) | 39% |
| | rules + residual | 0.825 (0.006) | 0.465 (0.007) | 0.448 (0.012) | 13% |
| 25% | data only | 0.751 (0.029) | −0.039 (0.438) | 0.056 (0.291) | 36% |
| | rules | 0.762 (0.026) | −0.127 (0.492) | 0.050 (0.238) | 6% |
| | residual | 0.755 (0.024) | 0.025 (0.384) | 0.061 (0.257) | 48% |
| | rules + residual | 0.756 (0.034) | 0.062 (0.311) | 0.102 (0.230) | 18% |
| 10% | data only | 0.710 (0.030) | 0.181 (0.200) | 0.111 (0.213) | 55% |
| | rules | 0.749 (0.019) | 0.261 (0.160) | 0.070 (0.265) | 8% |
| | residual | 0.705 (0.073) | 0.148 (0.273) | 0.104 (0.200) | 54% |
| | rules + residual | 0.703 (0.079) | 0.222 (0.237) | 0.060 (0.312) | 14% |

With all labels the residual shifts the 1150 °C and wall scores up by 0.01 to 0.03, about one standard deviation. With few labels the scores swing by 0.3 to 0.5 between
seeds because each seed labels a different set of furnaces (in some seeds every method scores below zero). No difference between methods stands out of that noise.

## Step 4: scored once on 50 new furnaces

After the networks and weights were fixed, all 36 saved networks were scored once on 30 new furnaces from the training ranges (seeds 5000+) and 20 new furnaces with
higher carbon conductivity (seeds 6000+), neither used before (`figures/residual_final_*.csv`; the script refuses a second run). R² for the 1150 °C distance / wall, all sensors working:

| Labels | Loss | New furnaces: 1150 °C / wall | Impossible | New high-conductivity: 1150 °C / wall | Impossible |
|---|---|---|---|---|---|
| 100% | data only | 0.431 / 0.438 | 25% | −0.076 / −0.248 | 41% |
| | rules | 0.438 / 0.418 | 7% | −0.006 / −0.164 | 7% |
| | residual | 0.466 / 0.473 | 32% | −0.049 / −0.231 | 51% |
| | rules + residual | 0.449 / 0.438 | 6% | −0.061 / −0.255 | 9% |
| 25% | data only | 0.333 / 0.362 | 31% | −0.531 / −0.687 | 42% |
| | rules | 0.403 / 0.395 | 3% | −0.552 / −0.692 | 8% |
| | residual | 0.377 / 0.409 | 43% | −0.368 / −0.550 | 57% |
| | rules + residual | 0.376 / 0.364 | 9% | −0.287 / −0.507 | 11% |
| 10% | data only | 0.026 / 0.083 | 48% | −0.168 / −0.168 | 63% |
| | rules | 0.099 / 0.040 | 7% | −0.069 / −0.194 | 6% |
| | residual | 0.028 / 0.134 | 45% | −0.222 / −0.245 | 64% |
| | rules + residual | 0.057 / 0.012 | 10% | −0.134 / −0.277 | 9% |

Skull R² is 0.78 to 0.88 on the in-range new furnaces and 0.62 to 0.82 on the high-conductivity ones, with no consistent differences between losses.

Rules + residual minus rules, with a 95% interval from resampling whole furnaces (predictions averaged over the three seeds):

| | Labels | 1150 °C | Wall |
|---|---|---|---|
| New furnaces | 100% | +0.016 (−0.017, +0.057) | +0.030 (−0.007, +0.071) |
| | 25% | −0.037 (−0.057, +0.010) | −0.020 (−0.039, −0.001) |
| | 10% | −0.034 (−0.066, +0.035) | −0.023 (−0.053, +0.044) |
| New high-conductivity | 100% | −0.057 (−0.141, +0.072) | −0.084 (−0.210, +0.060) |
| | 25% | **+0.223 (+0.079, +0.599)** | **+0.177 (+0.070, +0.504)** |
| | 10% | −0.029 (−0.059, +0.024) | −0.041 (−0.078, +0.018) |

## What this shows

- **The residual does not reliably improve accuracy.** Out of 18 comparisons on the new furnaces (3 label shares, 2 sets, 3 targets) only four have an interval that excludes
  zero, and they point both ways: skull +0.012 and wall −0.020 at 25% labels on the in-range furnaces, and +0.22 (1150 °C) and +0.18 (wall) at 25% labels on the
  high-conductivity furnaces. With all labels the gain is +0.02 to +0.03 and the intervals include zero.
- **The one large gain is not backed up.** It appears at 25% labels on high-conductivity furnaces, where every network scores below zero (−0.3 to −0.55). It does not appear at 10%
  or at 100% labels, and with 18 comparisons one wide-interval cell is what chance can produce. I would not report it as an effect. It would need more seeds and
  more furnaces to confirm.
- **Few labels hurt every method, and the residual does not rescue them.** At 10% labels the 1150 °C score on new furnaces falls from about 0.43 to about 0.03 to 0.10 for every loss.
- **Impossible predictions are fixed by the rules, not by the residual.** The residual alone is as bad as no physics (32% to 64%). Adding it to the rules makes them slightly
  worse in most cells (3 to 6 points at 25% and 10% labels and on the high-conductivity furnaces), and no different at full labels on the in-range new furnaces (7% against 6%),
  probably because the heat-conduction term sometimes pulls a prediction out of bounds.
- **Sensor failure.** The residual did not make the network more robust. At full labels on the new furnaces the 1150 °C score with two sensors out is 0.414 for rules + residual and 0.426 for rules.

## Why it does not help, and what would

The heat equation only constrains the total thermal resistance, and the thermocouples cannot separate the layers (Step 1). A loss cannot supply information that the sensors do not
carry. What would help more is better data: a thermocouple closer to the hot face or in the ceramic, a known hot-metal temperature and cooling-water flux, or a longer history per
furnace. A sensor-layout study (where a fourth thermocouple adds the most) would be the natural next experiment, and can be done with the same simulator.

## Caveats

- The residual assumes the day-0 thicknesses are known for every furnace, like all the other physics terms.
- Hot-metal and water temperatures are fixed at their nominal values. A real plant measures them, so this is realistic, but a bias in either would enter the residual.
- The admissible ranges come from `parameters.csv`. The carbon conductivity of the high-conductivity furnaces (38 to 45) lies outside the residual's range (12 to 37), so
  the residual cannot match those furnaces exactly. That may be part of why it does not help there, but I did not test it.
- The loss weight was chosen on one validation seed, and three seeds is small, especially with few labels, where the choice of labelled furnaces matters as much as the method.
- `test` and `test_ood` appear in `figures/residual_final_*.csv` for continuity. They had already been scored in Week 8 and in the follow-up, so they are not independent evidence. The two new sets are.
- Everything is simulated.

## Reproduce

```
python simulator/identifiability_check.py            # about 10 minutes, validation furnaces
python simulator/residual_experiment.py --tune       # loss weight, validation furnaces, about 25 minutes
python simulator/residual_experiment.py              # main study, 36 networks, about 1.5 hours; saves data/residual_models.pkl
python simulator/residual_experiment.py --final      # one shot on 50 new furnaces; refuses to run twice
python simulator/plot_residual.py && python simulator/plot_residual.py --final
```
