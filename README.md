# Freight Rate Prediction

An ML pipeline for predicting freight transportation prices
from historical shipment records.

## Dataset

- Development data: 48,000 labeled loads (January–October 2025)
- Final validation: 12,000 unlabeled loads (November–December 2025)
- December chart: 31 fixed-route daily predictions
- Target variable: posted_rate

## Approach

- Identified missing values, invalid weights and unusual freight prices.
- Compared native missing-value handling and two median imputation strategies.
- Investigated temporal distribution shifts and unstable quote signals.
- Engineered route, calendar and cyclical weekday features.
- Used expanding-window time-series cross-validation.
- Compared regression models and tuned their hyperparameters.
- Selected a distance-weighted XGBoost and LightGBM ensemble.
- Investigated model errors and feature importance using TreeSHAP.

## Validation Strategy

| Fold | Training Period | Validation Period |
|---|---|---|
| 1 | Jan–Apr | May–Jun |
| 2 | Jan–Jun | Jul–Aug |
| 3 | Jan–Aug | Sep–Oct |

Chronological splitting reflects the real-world requirement
of predicting future freight rates using historical information.

## Model Comparison

| Model | Average CV MAE ($) |
|---|---:|
| Median Baseline | 249.25 |
| Linear Regression | 184.65 |
| Random Forest | 170.59 |
| CatBoost (Rate Per Mile) | 139.60 |
| Optimized CatBoost | 138.64 |
| XGBoost | 137.47 |
| LightGBM | 136.71 |
| Initial Ensemble | 135.46 |
| Tuned Ensemble | 134.95 |

## Final Model

A 50:50 ensemble of XGBoost and LightGBM, trained
to predict freight rates per mile using distance-weighted
absolute error.

Final price = predicted rate per mile × distance.

### Performance

Pooled out-of-fold metrics:

- MAE: $135.12
- RMSE: $634.87
- R²: 0.8260

These results are based on chronological model-selection
folds. The independent final validation metrics are
calculated by Spotter after submission.

## Project Structure

- data/ — Provided datasets (excluded from version control)
- notebooks/ — Data exploration and distribution analysis
- experiments/ — Model comparisons and research experiments
- src/preprocess.py — Data cleaning and feature engineering
- src/final_model.py — Ensemble training and inference
- src/predict.py — Final prediction generation
- tests/ — Automated preprocessing tests
- score.py — Provided scoring script
- requirements.txt — Project dependencies

## Setup

Python 3.12 recommended.

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
```

Activate the environment, then run:

```bash
python -m pip install -r requirements.txt
```

Place the supplied datasets inside data/:

- train_test.csv
- validation.csv
- validation_predictions_template.csv
- december_chart_inputs.csv

## Running the Solution

Train and save the final model:

```bash
python -m src.final_model
```

Generate predictions:

```bash
python -m src.predict
```

Validate predictions and generate the December chart:

```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

## Testing

```bash
python -m unittest discover -s tests -v
```

## Reproducing Experiments

```bash
python -m experiments.baseline_check
python -m experiments.ensemble_tuning
python -m experiments.imputation_check
python -m experiments.error_analysis
python -m experiments.anomaly_check
```

## Limitations

- Unusual freight prices are difficult to predict from available inputs.
- Market conditions and feature relationships change over time.
- November and December target prices are unavailable.
- Only one year of historical data is provided, limiting
  the ability to learn annual seasonality.
- Production deployment would require monitoring for
  data drift and prediction errors.

## Outputs

- freight_ensemble.joblib
- validation_predictions.csv
- data/december_chart_inputs.csv (with predictions)
- scorer_results/candidate_december.png