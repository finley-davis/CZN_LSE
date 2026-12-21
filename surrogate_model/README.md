# Salinity prediction model

## What it does

The model predicts salinity at each point in a simulation. It learns from past
simulation cases and uses the location and land-surface information to make
predictions.

Each point is described by four inputs:

- `x`: horizontal location
- `z`: vertical location
- `land_surface_elevation`: land height at that horizontal location
- `lse_difference`: upland LSE minus transition-node LSE

The transition node is at `x = 100`; the upland node is at `x = 200`. The
difference is calculated once for each case and shared by all points in that
case. Each case file must include `x`, `z`, `salinity`, and
`land_surface_elevation`, with data at both node locations.

## Run the evaluation

In a terminal, move to this folder and run:

```sh
python3 evaluate.py
```

The script holds out one whole case at a time, trains on the other cases, and
prints the prediction error. It also saves a chart of each case's RMSE as
`outputs/rmse_by_case.png`. Holding out a whole case checks whether the model
can predict a simulation it did not train on.

It saves a salinity matrix and a plot for the case selected by `TEST_CASE` in
`config.py`, under the `outputs` folder.

## Test random forest sensitivity

Run:

```sh
python3 sensitivity.py
```

The script changes one random forest parameter at a time and measures mean
RMSE using leave-one-case-out evaluation. It tests `n_estimators`,
`min_samples_leaf`, and `max_features` around the current settings. Each result
shows the mean RMSE, its variation across held-out cases, and its change from
the baseline; a lower RMSE means better predictions. It saves a plot to
`outputs/rf_parameter_sensitivity.png`.

## Predict a new case

First, open `new_case/generate_new_case.py` and enter values for
`TRANSITION_LSE` and `UPLAND_LSE`. The script uses `TEMPLATE_CASE` as the
starting profile and smoothly adjusts the LSE between x=100 and x=200, while
preserving the original profile shape.

Prepare a CSV for the new simulation with `x`, `z`, and
`land_surface_elevation` columns. It does not need a `salinity` column, but it
must include data at x=100 (transition node) and x=200 (upland node).

From the `surrogate_model` folder, create the input and run the prediction:

```sh
python3 new_case/generate_new_case.py
python3 new_case/predict_new_case.py
```

The script trains a random forest on all existing cases, calculates the new
case's upland-minus-transition LSE difference, and predicts salinity. It saves
the predictions at the input points, an interpolated matrix, and a salinity
chart in `new_case/outputs`.
Predictions may be less reliable when the new LSE difference is outside the
range seen in the training cases.

## Find a possible LSE threshold

To check whether mean salinity changes direction as the LSE difference changes,
run:

```sh
python3 analyze_lse_threshold.py
```

For each case, the script calculates the average salinity across its mesh
points. It fits a simple curved line and reports its turning point as an
estimated LSE difference. The plot is saved in `outputs`.

This is an estimate from the available cases, not proof that the LSE difference
causes the change. With only 20 cases, treat the result as exploratory and avoid
extrapolating beyond the LSE differences in those cases.

## Random Forest Settings

The current settings in `model.py` are:

```python
RandomForestRegressor(
    n_estimators = 100,
    min_samples_leaf = 5,
    n_jobs = -1,
    random_state = 223,
)
```

- `n_estimators = 100`: build 100 trees and combine their predictions.
- `min_samples_leaf = 5`: require at least 5 training points in each final
  tree leaf. This can make predictions less sensitive to individual points.
- `n_jobs = -1`: use all available CPU cores for training.
- `random_state = 223`: make the random choices repeatable between runs.

## Plot a random forest tree

Run:

```sh
python3 plot_tree.py
```

The script saves the first tree in a random forest trained on all cases to
`outputs/random_forest_tree.png`. The plot shows the tree through depth 3 to
keep it readable.

## Current limitations

The model only uses the four inputs listed above; it does not use tides or storm
surge information. I may test a CNN later, but it would need the point data
reshaped into a regular grid, and the current 20 simulation cases may be too
few for a CNN to learn reliably. I'll keep the RF regardless
