# Supervised learning: customer churn and house prices

Two end-to-end supervised learning projects: one **classification**, one **regression**.

| Notebook | Task | Dataset |
|---|---|---|
| [`churn_classification.ipynb`](churn_classification.ipynb) | Will a telecom customer leave? | [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d), 7,043 customers |
| [`house_price_regression.ipynb`](house_price_regression.ipynb) | What is a neighbourhood's median house value? | California Housing (1990 census, via scikit-learn), 20,640 block groups |

The `.py` files next to each notebook are the readable source.

## 1. Customer churn (classification)
**Process:**
1. Clean the 11 blank `TotalCharges` values (new customers).
2. Explore churn drivers.
3. Make a stratified train/test split.
4. Preprocess inside a `ColumnTransformer` pipeline, so nothing leaks.
5. Compare 5 models with stratified 5-fold cross-validation.
6. Tune logistic regression, including class weights for the imbalance.
7. Evaluate once on the held-out test set.

Cross-validated comparison:

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Logistic regression | 0.802 | 0.653 | 0.543 | 0.592 | **0.846** |
| Random forest | 0.802 | 0.672 | 0.496 | 0.570 | 0.845 |
| Decision tree (depth 5) | 0.791 | 0.634 | 0.513 | 0.565 | 0.829 |
| KNN (k = 15) | 0.782 | 0.595 | 0.562 | 0.578 | 0.822 |
| Naive Bayes | 0.697 | 0.461 | **0.848** | 0.597 | 0.821 |

**Tuned model** (logistic regression, C = 0.1, balanced class weights), on the test set:
- It catches **79% of customers who churn**, up from about 54% before balancing.
- ROC AUC is 0.841.
- The trade-off: more false alarms (precision 0.51), which is acceptable when a retention call is cheap.

**Churn drivers:**
- Higher risk: month-to-month contracts, short tenure, fibre internet, paying by electronic cheque.
- Lower risk: one- or two-year contracts, tech support, online security.

## 2. House prices (regression)
**Process:**
1. Explore, noting the $500k cap on the target.
2. Fit linear regression, a decision tree and a random forest.
3. Compare R², MAE and RMSE.
4. Confirm the ranking with 5-fold cross-validation.
5. Analyse the residuals and feature importance.

| Model | R² (test) | MAE | RMSE |
|---|---|---|---|
| Linear regression | 0.576 | $53.3k | $74.6k |
| Decision tree (depth 10) | 0.682 | $43.3k | $64.5k |
| Random forest | **0.806** | **$32.6k** | **$50.4k** |

Cross-validated R²: random forest 0.812 ± 0.008 vs linear regression 0.601 ± 0.017.
Median income and location drive prices, and the relationship is clearly non-linear.

## Run it yourself
```bash
pip install -r requirements.txt
jupyter notebook
```
