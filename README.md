# Diamond Price Prediction

A regression project that predicts diamond prices from physical and quality characteristics, and compares linear vs. non-linear modeling approaches.

## Why this project

Price prediction is a classic regression problem, but this dataset has a twist: price scales non-linearly with carat weight, which makes it a good demonstration of *why* model choice matters — not every problem is well-served by a linear model, even when the features are strong predictors.

## Dataset

~54,000 diamonds with 10 features — carat, cut, color, clarity, depth, table, and physical dimensions (x/y/z) — sourced via `seaborn.load_dataset("diamonds")`.

## What's inside

- **Data cleaning** — removed 20 rows with physically impossible zero dimensions
- **EDA** — price relationships with carat, cut, and clarity; correlation heatmap of numeric features
- **Feature engineering** — ordinal encoding for cut/color/clarity (these have a natural quality ordering, so ordinal encoding preserves more signal than one-hot encoding)
- **Model comparison** — Linear Regression, Ridge Regression, and Gradient Boosting
- **Evaluation** — MAE, RMSE, R², predicted-vs-actual plot, and feature importance ranking

## Results

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | $790.37 | $1,201.39 | 0.910 |
| Ridge Regression | $790.46 | $1,201.02 | 0.910 |
| **Gradient Boosting** | **$282.40** | **$533.37** | **0.982** |

**Key finding:** Gradient Boosting cut prediction error by nearly two-thirds compared to the linear models. The linear models plateau around R²=0.91 because they can't capture how price accelerates non-linearly with carat — a 2-carat diamond costs far more than double a comparable 1-carat diamond. Carat was the single most important feature, followed by the diamond's physical dimensions and clarity.

### Sample visualizations

**Price relationships with carat, cut, and clarity**
![Price relationships](images/price_relationships.png)

**Predicted vs actual price (Gradient Boosting)**
![Predicted vs actual](images/predicted_vs_actual.png)

## How to run it

```bash
git clone https://github.com/<your-username>/diamond-price-prediction.git
cd diamond-price-prediction
pip install -r requirements.txt
jupyter notebook diamond_price_prediction.ipynb
```

## Tech stack

Python · pandas · scikit-learn · seaborn · matplotlib · Jupyter

## Possible next steps

- Log-transform price and carat to see how much that alone helps the linear models
- Try XGBoost/LightGBM for further accuracy gains
- Add interaction terms between carat and clarity/cut

## License

MIT — see [LICENSE](LICENSE)
