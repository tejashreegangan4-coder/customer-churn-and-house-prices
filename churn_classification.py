# %% [markdown]
# # Predicting customer churn (classification)
#
# **Business question:** which telecom customers are about to leave, so the retention team can contact them first?
#
# **Data:** IBM's public *Telco Customer Churn* sample: 7,043 customers, their services, contract and billing, and whether they left (`Churn`).
#
# **Steps:** clean → explore → split with stratification → preprocess inside a pipeline → compare five classic models with
# stratified 5-fold cross-validation → tune the best one → evaluate on a held-out test set → explain the result.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
RANDOM_STATE = 42

df = pd.read_csv("data/telco_customer_churn.csv")
print(df.shape)
df.head()

# %% [markdown]
# ## 1. Cleaning
# `TotalCharges` is stored as text because 11 brand-new customers (tenure 0) have a blank value.
# Their total charges are really 0, so we fill them with 0. `customerID` is just an identifier and says nothing about behaviour, so it goes.

# %%
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip(), errors="coerce")
print("Blank TotalCharges:", df["TotalCharges"].isna().sum(), "| their tenure:", df.loc[df["TotalCharges"].isna(), "tenure"].unique())
df["TotalCharges"] = df["TotalCharges"].fillna(0)
df = df.drop(columns=["customerID"])
df["Churn"] = (df["Churn"] == "Yes").astype(int)
print("Duplicates:", df.duplicated().sum())

# %% [markdown]
# ## 2. Exploration
# The classes are **imbalanced**: about 27% churn. A model that always says "stays" would already be 73% accurate,
# so accuracy alone is misleading. We will watch **recall** (how many leavers we catch), **F1** and **ROC AUC** as well.

# %%
print(df["Churn"].value_counts(normalize=True).rename({0: "stayed", 1: "churned"}).round(3))

fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
sns.barplot(data=df, x="Contract", y="Churn", errorbar=None, ax=axes[0]).set_title("Churn rate by contract")
sns.histplot(data=df, x="tenure", hue="Churn", bins=36, multiple="stack", ax=axes[1]).set_title("Tenure (months)")
sns.boxplot(data=df, x="Churn", y="MonthlyCharges", ax=axes[2]).set_title("Monthly charges")
plt.tight_layout()
plt.show()

# %%
cat_cols = [c for c in df.columns if df[c].dtype == "object"]
rates = {c: df.groupby(c)["Churn"].mean() for c in ["InternetService", "PaymentMethod", "TechSupport", "OnlineSecurity"]}
pd.concat(rates, names=["feature", "value"]).round(2).to_frame("churn rate")

# %% [markdown]
# Clear patterns already: **month-to-month contracts**, **short tenure**, **fibre internet**, **electronic cheque** payments and
# **no tech support** all go with much higher churn.

# %% [markdown]
# ## 3. Train/test split and preprocessing pipeline
# The split is **stratified** so both parts keep the 27% churn rate. Scaling and one-hot encoding live inside a
# `ColumnTransformer` + `Pipeline`, so they are fitted on training folds only, with no leakage into validation or test data.

# %%
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

X = df.drop(columns=["Churn"])
y = df["Churn"]
num_cols = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
cat_cols = [c for c in X.columns if c not in num_cols]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)
preprocess = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])
print(f"train {X_train.shape}, test {X_test.shape}, churn rate train {y_train.mean():.1%} / test {y_test.mean():.1%}")

# %% [markdown]
# ## 4. Compare five models with stratified 5-fold cross-validation

# %%
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import FunctionTransformer

to_dense = FunctionTransformer(lambda a: a.toarray() if hasattr(a, "toarray") else a, accept_sparse=True)
models = {
    "Logistic regression": LogisticRegression(max_iter=2000),
    "KNN (k=15)": KNeighborsClassifier(n_neighbors=15),
    "Naive Bayes": Pipeline([("dense", to_dense), ("nb", GaussianNB())]),
    "Decision tree (depth 5)": DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE),
    "Random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=-1),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
rows = []
for name, clf in models.items():
    pipe = Pipeline([("prep", preprocess), ("model", clf)])
    s = cross_validate(pipe, X_train, y_train, cv=cv, scoring=["accuracy", "precision", "recall", "f1", "roc_auc"])
    rows.append({"model": name, **{k[5:]: v.mean() for k, v in s.items() if k.startswith("test_")}})
results = pd.DataFrame(rows).set_index("model").sort_values("roc_auc", ascending=False).round(3)
results

# %%
results[["recall", "f1", "roc_auc"]].plot.barh(figsize=(8, 4), title="Cross-validated scores (higher is better)")
plt.xlim(0, 1)
plt.tight_layout()
plt.show()

# %% [markdown]
# Logistic regression is the strongest or near-strongest on ROC AUC, and it is easy to explain, which matters
# when the retention team asks *why* a customer was flagged. Naive Bayes catches the most churners (high recall)
# but raises many false alarms (low precision).
#
# ## 5. Tune logistic regression, and handle the imbalance
# `class_weight="balanced"` tells the model that missing a churner costs more, trading some precision for much better recall.

# %%
pipe = Pipeline([("prep", preprocess), ("model", LogisticRegression(max_iter=2000))])
grid = GridSearchCV(
    pipe,
    {"model__C": [0.01, 0.1, 1, 10], "model__class_weight": [None, "balanced"]},
    scoring="f1", cv=cv, n_jobs=-1,
)
grid.fit(X_train, y_train)
print("Best settings:", grid.best_params_, "| CV F1:", round(grid.best_score_, 3))
best = grid.best_estimator_

# %% [markdown]
# ## 6. Final check on the untouched test set

# %%
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, RocCurveDisplay, roc_auc_score

pred = best.predict(X_test)
proba = best.predict_proba(X_test)[:, 1]
print(classification_report(y_test, pred, target_names=["stayed", "churned"]))
print(f"Test ROC AUC: {roc_auc_score(y_test, proba):.3f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["stayed", "churned"], cmap="Blues", ax=axes[0])
RocCurveDisplay.from_predictions(y_test, proba, ax=axes[1], name="Tuned logistic regression")
axes[1].plot([0, 1], [0, 1], "--", color="grey")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 7. What drives churn?
# The logistic regression coefficients (on scaled and one-hot features) show which factors push a customer toward leaving (positive) or staying (negative).

# %%
names = best.named_steps["prep"].get_feature_names_out()
coef = pd.Series(best.named_steps["model"].coef_[0], index=[n.split("__", 1)[1] for n in names])
top = pd.concat([coef.nsmallest(8), coef.nlargest(8)])
top.sort_values().plot.barh(figsize=(8, 6), color=["#2a7ab9" if v < 0 else "#d94f3d" for v in top.sort_values()])
plt.title("Top factors: red raises churn risk, blue lowers it")
plt.axvline(0, color="grey", lw=1)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Takeaways
# - With 27% churners, **accuracy hides the real problem**. Recall, F1 and ROC AUC tell you how well leavers are caught.
# - Putting preprocessing **inside the pipeline** keeps cross-validation honest.
# - Balancing class weights caught far more churners at the cost of more false alarms. That's a business trade-off: a retention call is cheap, a lost customer is not.
# - The drivers match intuition: short tenure, month-to-month contracts, fibre internet and electronic cheque payments raise risk, while long contracts and tech support lower it.
