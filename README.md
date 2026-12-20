# Estimating blast furnace hearth wear from thermocouples

Can you tell how much of a blast furnace hearth lining is left, and how thick the protective skull on it is, from three thermocouples in the wall? And what happens to that estimate when one of the thermocouples fails?

I'm a ceramic engineering student at NIT Rourkela, and this is an independent project. The hearth lining is a refractory, so wear is a materials problem first. The neural networks are only there to read the thermocouples.

**Everything here runs on simulated data.** The code includes a heat-transfer model of the hearth wall, and the furnaces are generated from it. Real plant data was only used to set sensor noise and how often sensors drop out. Nothing has been checked against a real furnace, and no domain expert has looked at the physics.

**Live dashboard:** https://hearth-pinn-wear-estimation-yv5bf5el9qzcdg6kkqumh6.streamlit.app/ (free hosting, so click the wake-up button if it is asleep)
**Full report:** [report/hearth-wear-estimation-report.docx](report/hearth-wear-estimation-report.docx)

![The simulated hearth wall](figures/report/wall-model.png)

## What I did

The simulator models one slice of the wall: hot metal, the skull, a ceramic layer, carbon blocks, a backing layer and cooling water. Over two simulated years the lining wears, the skull grows and melts, and the thermocouples record temperatures with noise and outages. I generated 200 such furnaces and split them by furnace into 140 for training, 30 for validation and 30 for testing, plus 20 more with a carbon conductivity outside the training range. The 30 test and 20 out-of-range furnaces were kept unseen until the end.

The 1150 °C isotherm is the line inside the wall where the temperature is 1150 °C, about where liquid iron freezes. Its distance from the carbon cold face is one of the three things estimated, along with the skull thickness and the remaining wall.

I compared three ways of estimating the change in skull, wall and 1150 °C isotherm position:

- a classical method that extends the line through two thermocouples,
- a GRU network trained on the readings (ridge and boosted trees were added in a follow-up),
- the same GRU with two physical constraints added to its loss: thicknesses can't be negative, and the wall can't grow back.

## Results

On the 30 test furnaces, all sensors working (R² of the change since day 0; the last column is the share of predictions that break a physical rule):

| | Skull | Wall | Impossible predictions |
|---|---|---|---|
| Classical | −0.55 | −0.94 | 30% |
| GRU | 0.86 | 0.24 | 27% |
| GRU with physical constraints | 0.85 | 0.34 | 8% |

![Results on test and out-of-distribution furnaces](figures/report/final-results.png)

- Both networks beat the classical method by a wide margin. The classical one is worse than guessing "no change".
- The skull is easy to estimate. The wall is not: all three thermocouples sit in the same heat-flow path, so they can't tell ceramic wear from carbon wear, and other things (skull, conductivity, flow) move the readings more than wear does.
- The constraints cut impossible predictions from 27% to 8% without losing accuracy.

The test sets were scored once for this table, after all settings were fixed. The script refuses to run a second time.

## Follow-up: is the network needed?

I then added simpler models, gave every model the number of days since day 0, and scored everything on 50 new furnaces ([details](docs/findings_followup.md)). R² for skull / 1150 °C / wall:

| | New furnaces (30) | New out-of-distribution furnaces (20) |
|---|---|---|
| GRU with constraints | 0.83 / 0.34 / 0.31 | 0.74 / 0.26 / 0.19 |
| GRU with constraints, plus day | 0.82 / 0.34 / 0.31 | 0.76 / 0.40 / 0.37 |
| Boosted trees, plus day | 0.80 / 0.43 / 0.41 | 0.68 / 0.33 / 0.33 |

- **Inside the training ranges the GRU is not shown to be better than boosted trees.** Outside them it holds up better, mainly on the skull.
- **Clipping the outputs removes all impossible predictions**, so the loss constraints are not needed for that.
- Re-tuning the GRU with the day input (longer window) won on validation but did not help on the new furnaces, so the original setting stays.
- The higher in-range wall score from the constraints did not repeat on the new furnaces.
- Losing two sensors barely mattered on the first test set but cost about 0.07 R² on the new in-range furnaces.

## Does a heat-conduction loss help?

The "physics" in the networks above is two inequality rules, so I also tried a loss built on the heat equation: the network proposes the thicknesses and the unknown material values, a steady heat-conduction model turns them into thermocouple readings, and the loss is the mismatch ([details](docs/findings_residual.md)). I tested it with all wear labels and with only 25% or 10% of furnaces labelled, and scored everything once on 50 new furnaces.

**It did not reliably help.** Of 18 comparisons on the new furnaces, 4 had a bootstrap interval that excluded zero (so 14 spanned zero), and those 4 pointed both ways. With all labels it moved the 1150 °C and wall scores by +0.02 to +0.03, inside the noise. With few labels the scores depend mostly on which furnaces happen to be labelled, and one apparent gain (+0.2, on high-conductivity furnaces with 25% labels) did not show up at 10% or 100%. The reason is in the physics: a 10 cm change in wall thickness moves the thermal resistance by only a few percent, so the thermocouples cannot show it, and a loss cannot add information the sensors do not carry. The residual rules out errors of about 20 cm, not 10 cm.

![What the heat-conduction residual can see](figures/identifiability.png)

## Limits

One-dimensional wall slice. The ceramic conductivity, the hot-side heat transfer coefficient, the skull growth and melt rates and the heat capacities are assumptions (see `parameters.csv`, where every value is marked sourced or assumed). The simulated furnaces never reach end of life. Three seeds, 30 test furnaces. The classical method is a simple version of the industry approach, not a commercial one. The first physics-informed network uses two inequality constraints; the heat-equation version is tested separately and did not help. Absolute thicknesses, and so the share of impossible predictions, assume the day-0 values are known; in a real furnace the day-0 skull is not.

## Running it

```
pip install -r requirements.txt
python simulator/make_dataset.py            # generates the data (not committed)
python simulator/train_pinn.py              # the four-way comparison of the physical rules
python simulator/sensor_dropout.py          # sensor-failure experiment
python simulator/followup.py                     # follow-up models on validation furnaces
python simulator/final_evaluation.py        # development run on validation furnaces
python simulator/residual_experiment.py     # heat-conduction loss study (about 1.5 hours)
python -m pytest tests -q
```

The dashboard needs only `pip install -r dashboard/requirements.txt` and `python -m streamlit run dashboard/app.py`. Its two networks are stored as small NumPy files in `dashboard/assets/`, trained with one seed as a demonstration; the numbers above come from the three-seed runs in `figures/`.

## Folders

`simulator/` model, dataset generator, baselines and training code · `tests/` · `docs/` scope, data dictionary and notes for each stage · `figures/` result tables and plots · `dashboard/` · `report/` · `parameters.csv`

## Licence and credit

MIT licence. This project was built with Claude (Anthropic), which wrote the code and first drafts; see "Who did what" below.

**Who did what.** Claude (Anthropic) wrote all of the code in this repository (simulator, training and experiment code, tests, dashboard) and the first drafts of the report and docs. I chose the topic, directed the work, ran it and published it. I did not write the code myself; I am learning it by working through it, and I will update this section as I take over parts of it.

## Reproduce the headline numbers

```
pip install -r requirements.txt
python reproduce.py
```

This rebuilds the two headline tables from the saved per-run results, checks they match the committed tables, and runs the tests. It does not retrain anything, because the test furnaces were scored once and must not be reused. The same tests run automatically on every push (GitHub Actions).
