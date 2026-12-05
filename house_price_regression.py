# %% [markdown]
# # Predicting house prices (regression)
#
# **Question:** given facts about a California neighbourhood (income, house age, rooms, location), what is its median house value?
#
# **Data:** the *California Housing* dataset (1990 US census, 20,640 block groups), saved in `data/california_housing.csv`.
# The target `MedHouseVal` is in units of $100,000.
#
# **Steps:** explore → split → fit linear regression, a decision tree and a random forest → compare R², MAE and RMSE → check residuals → see what matters.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
RANDOM_STATE = 42

df = pd.read_csv("data/california_housing.csv")
print(df.shape)
df.describe().T.round(2)

# %% [markdown]
# ## 1. Exploration
# Two things stand out: the target is **capped at 5.0** ($500k, a quirk of the census data), and **median income**
# is by far the strongest single predictor.

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
sns.histplot(df["MedHouseVal"], bins=50, ax=axes[0]).set_title("Target: note the spike at the 5.0 cap")
axes[1].scatter(df["MedInc"], df["MedHouseVal"], s=3, alpha=0.2)
axes[1].set(title="Income vs value", xlabel="MedInc (×$10k)", ylabel="MedHouseVal (×$100k)")
sc = axes[2].scatter(df["Longitude"], df["Latitude"], c=df["MedHouseVal"], s=3, cmap="viridis")
axes[2].set(title="Location: the coast is pricier", xlabel="Longitude", ylabel="Latitude")
plt.colorbar(sc, ax=axes[2])
plt.tight_layout()
plt.show()

df.corr()["MedHouseVal"].drop("MedHouseVal").sort_values().round(2)

# %% [markdown]
# ## 2. Split and train three models

# %%
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

X = df.drop(columns=["MedHouseVal"])
y = df["MedHouseVal"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)

models = {
    "Linear regression": make_pipeline(StandardScaler(), LinearRegression()),
    "Decision tree (depth 10)": DecisionTreeRegressor(max_depth=10, random_state=RANDOM_STATE),
    "Random forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1),
}
rows, fitted = [], {}
for name, m in models.items():
    m.fit(X_train, y_train)
    p = m.predict(X_test)
    fitted[name] = m
    rows.append({
        "model": name,
        "R²": r2_score(y_test, p),
        "MAE ($k)": mean_absolute_error(y_test, p) * 100,
        "RMSE ($k)": np.sqrt(mean_squared_error(y_test, p)) * 100,
    })
scores = pd.DataFrame(rows).set_index("model").round(3)
scores

# %% [markdown]
# R² is the share of the variation in house values the model explains (1.0 = perfect). MAE is the average miss, in thousands of dollars.
# RMSE punishes big misses more. The random forest wins clearly, because prices depend on location and income in **non-linear** ways
# that a straight line can't capture.
#
# Cross-validation confirms the ranking isn't luck from one split:

# %%
cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
for name in ["Linear regression", "Random forest"]:
    s = cross_val_score(models[name], X, y, cv=cv, scoring="r2", n_jobs=-1)
    print(f"{name:20s} CV R² = {s.mean():.3f} ± {s.std():.3f}")

# %% [markdown]
# ## 3. Residuals: where does the best model go wrong?

# %%
rf = fitted["Random forest"]
pred = rf.predict(X_test)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
axes[0].scatter(y_test, pred, s=4, alpha=0.3)
axes[0].plot([0, 5], [0, 5], "r--")
axes[0].set(title="Predicted vs actual", xlabel="actual", ylabel="predicted")
sns.histplot(y_test - pred, bins=60, ax=axes[1]).set_title("Errors (actual − predicted)")
plt.tight_layout()
plt.show()

# %% [markdown]
# Errors are centred on zero. The model under-predicts the most expensive areas, partly because of the $500k cap:
# their true values are higher than the data says.
#
# ## 4. What matters most?

# %%
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values()
imp.plot.barh(figsize=(7, 4), title="Random forest feature importance")
plt.tight_layout()
plt.show()

lin = fitted["Linear regression"]
pd.Series(lin[-1].coef_, index=X.columns).round(3).sort_values().to_frame("linear coef (scaled)")

# %% [markdown]
# ## Takeaways
# - **Median income** dominates, followed by **location** (latitude and longitude together act like a map of coastal prices).
# - The random forest explains about 80% of the variation, against about 60% for linear regression: non-linear patterns matter here.
# - Always look at residuals: here they reveal the capped target, a data issue no model can fully fix.
