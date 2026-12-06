# Customer Churn Prediction

Predicts which telecom customers are likely to cancel, so a retention team can act before they leave. The model is a scikit-learn pipeline served through a FastAPI endpoint, packaged with Docker and deployed on Render.

**Live demo:** https://churn-prediction-7duw.onrender.com/docs

> The demo runs on a free instance that spins down when idle, so the first request after a quiet spell can take a while to respond.

## Results at a glance

| | |
|---|---|
| Final model | Logistic regression (cross-validated ROC-AUC 0.847) |
| Decision threshold | 0.08, chosen by cost (see below), not the default 0.5 |
| Test-set recall | 93.3% (349 of 374 churners caught) |
| Test-set precision | 38.5% |
| Test-set cost | $40,400, against $51,750 for flagging everyone and $187,000 for flagging nobody |

The cost figures rest on assumed costs, explained in the threshold section.

## Data

[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) from Kaggle: 7,043 customers and 21 columns, with about 26.5% churn (1,869 churned, 5,174 stayed).

One cleaning step: 11 rows had a blank `TotalCharges`. All 11 were customers with a tenure of 0 (brand-new, not yet billed), so the blanks were filled with 0.

The data was split 80/20 with stratification (5,634 training and 1,409 test customers). All model selection and threshold tuning used the training set only. The test set was used once, at the end.

## Exploratory findings

Churn is highest among new customers on flexible plans.

| Segment | Churn rate |
|---|---|
| Month-to-month contract | about 43% |
| One-year contract | about 11% |
| Two-year contract | about 3% |
| Fiber optic internet | about 42% |
| DSL internet | about 19% |
| No internet service | about 7% |
| Electronic check payment | about 45% (other methods about 15-19%) |

Churners averaged about 18 months of tenure against about 37 for customers who stayed, and paid about $74 a month against about $61.

![Churn rate by contract](reports/figures/churn_by_contract.png)
![Tenure by churn](reports/figures/tenure_distribution_by_churn.png)

## Approach

1. **Preprocessing:** one-hot encoding for the categorical columns, standard scaling for `tenure`, `MonthlyCharges` and `TotalCharges`, inside a scikit-learn `Pipeline`, so the exact same steps run in training and in the API.
2. **Model comparison:** four models scored with the same 5-fold stratified cross-validation on the training set.
3. **Threshold selection:** a cost-based sweep over out-of-fold predictions.
4. **Explainability:** SHAP values for the final model.
5. **Serving:** the fitted pipeline and the threshold are saved to `models/` and loaded by a FastAPI app, which runs in a Docker container.

### Model comparison (5-fold cross-validation, default 0.5 cutoff)

| Model | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|
| Baseline (always predicts "stays") | 0.500 | 0.000 | 0.000 | 0.000 |
| Logistic regression | 0.847 | 0.650 | 0.546 | 0.593 |
| Random forest | 0.829 | 0.632 | 0.477 | 0.543 |
| XGBoost | 0.846 | 0.653 | 0.526 | 0.582 |

Logistic regression and XGBoost are effectively tied, and both beat the random forest. I kept logistic regression because it is simpler, easier to explain, and works directly with SHAP's linear explainer. The models used near-default settings, with no hyperparameter search. Every run is logged to MLflow.

## Cost-based threshold

A churn probability needs a cutoff before anyone can act on it. The default 0.5 treats both mistakes as equally costly, which is rarely true in a business.

**Assumed costs** (there is no real company data, so these are assumptions):

- **Missed churner: $500.** Churners pay about $74 a month, so keeping one for roughly 6-7 more months is worth about $500.
- **Wasted retention offer: $50.**
- Correct decisions cost nothing.

I swept thresholds from 0.01 to 0.85 over out-of-fold predictions on the training set (each customer scored by a model that never saw them) and picked the lowest total cost.

![Cost by threshold](reports/figures/threshold_cost.png)

| Strategy (training set, 5,634 customers) | Total cost |
|---|---|
| Flag nobody | $747,500 |
| Default cutoff (0.5), recall 54.6% | $361,600 |
| Flag everyone | $206,950 |
| **Cost-based cutoff (0.08), recall 96.1%** | **$142,950** |

The cost curve is flat between roughly 0.06 and 0.15, so the exact choice is not sensitive to small changes.

**Sensitivity to the cost ratio:**

| Cost ratio (miss : offer) | Best threshold | Recall |
|---|---|---|
| 5 : 1 | 0.17 | 90.5% |
| 10 : 1 | 0.08 | 96.1% |
| 20 : 1 | 0.05 | 97.9% |

The costlier a miss, the lower the best threshold, and it stays far below 0.5 in every case.

## Final test-set results

The final pipeline was fitted on the full training set and checked once on the held-out test set at a threshold of 0.08:

| Metric | Value |
|---|---|
| Churners caught (true positives) | 349 |
| Churners missed (false negatives) | 25 |
| Wasted offers (false positives) | 558 |
| Correctly left alone (true negatives) | 477 |
| Recall | 93.3% |
| Precision | 38.5% |
| Total cost | $40,400 |

For comparison on the same