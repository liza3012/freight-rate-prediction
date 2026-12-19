# Freight Rate Prediction

This project predicts freight transportation costs using machine learning.

## Approach

- Explored 48,000 historical freight records.
- Treated zero and negative weights as missing values.
- Created date-related features.
- Used January–August for training and September–October for validation.
- Compared Linear Regression and three CatBoost configurations.
- Selected the CatBoost rate-per-mile model based on its lowest MAE.

## Model Results

| Model | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Linear Regression | 194.30 | 644.19 | 0.8218 |
| CatBoost | 120.13 | 632.85 | 0.8280 |
| Robust CatBoost | 112.57 | 634.76 | 0.8270 |
| Rate Per Mile | 109.98 | 634.46 | 0.8271 |

## Setup

Python 3.12 is recommended.

Place the provided datasets inside the data folder:

- train_test.csv
- validation.csv
- validation_predictions_template.csv
- december_chart_inputs.csv

The datasets are excluded from GitHub to protect company data.

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run the project

Explore the data:

```bash
python notebooks/explore_data.py
```

Train the model:

```bash
python src/train.py
```

Generate predictions:

```bash
python src/predict.py
```

Validate predictions and generate the December chart:

```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

## Outputs

- freight_model.cbm
- validation_predictions.csv
- scorer_results/candidate_december.png

The final model is retrained on all 48,000 labeled records
after model selection.