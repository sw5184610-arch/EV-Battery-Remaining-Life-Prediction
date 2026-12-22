"""Step 2: compare models, testing on batteries not used for training."""
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (AdaBoostRegressor, BaggingRegressor,
                              GradientBoostingRegressor, RandomForestRegressor)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

HERE = Path(__file__).parent
FEATURES = ["cycle", "ambient_temperature", "discharge_current", "capacity",
            "internal_resistance", "avg_voltage", "avg_temperature", "discharge_time"]

df = pd.read_csv(HERE / "battery_cycles.csv")
X, y, groups = df[FEATURES], df["remaining_life"], df["battery"]

def scaled(model):
    return make_pipeline(StandardScaler(), model)


models = {
    "Linear Regression": LinearRegression(),
    "Ridge": scaled(Ridge()),
    "Lasso": scaled(Lasso(alpha=0.1)),
    "KNN": scaled(KNeighborsRegressor()),
    "SVR": scaled(SVR(C=100)),
    "Decision Tree": DecisionTreeRegressor(max_depth=5, random_state=42),
    "Bagging": BaggingRegressor(n_estimators=100, random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=100, min_samples_leaf=5, random_state=42),
    "AdaBoost": AdaBoostRegressor(random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
}

cv = GroupKFold(n_splits=5)
results, predictions = [], {}
for name, model in models.items():
    pred = cross_val_predict(model, X, y, groups=groups, cv=cv)
    predictions[name] = pred
    mse = mean_squared_error(y, pred)
    r2 = r2_score(y, pred)
    results.append({
        "model": name,
        "MAE": mean_absolute_error(y, pred),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R2": r2,
        "Adjusted R2": 1 - (1 - r2) * (len(y) - 1) / (len(y) - len(FEATURES) - 1),
    })

results = pd.DataFrame(results).sort_values("MAE")
print(results.round(3).to_string(index=False))
results.to_csv(HERE / "results.csv", index=False)

best = results.iloc[0]["model"]
print("Best model:", best)

plt.scatter(y, predictions[best], s=12)
plt.plot([0, y.max()], [0, y.max()], "k--")
plt.xlabel("Actual remaining cycles")
plt.ylabel("Predicted remaining cycles")
plt.title(f"{best} (unseen batteries, simulated data)")
plt.savefig(HERE / "predicted_vs_actual.png", dpi=150)

# Each battery gets the model that did not see it during training
saved = {}
for train_rows, test_rows in cv.split(X, y, groups):
    model = clone(models[best]).fit(X.iloc[train_rows], y.iloc[train_rows])
    for battery in groups.iloc[test_rows].unique():
        saved[battery] = model
# Prediction range: where 80% of the errors on unseen batteries fell
errors = y - predictions[best]
low, high = np.quantile(errors, [0.1, 0.9])

# Feature importance: how much the error rises when one column is shuffled
scores = [permutation_importance(saved[groups.iloc[test].iloc[0]], X.iloc[test], y.iloc[test],
                                 scoring="neg_mean_absolute_error", n_repeats=5,
                                 random_state=42).importances_mean
          for _, test in cv.split(X, y, groups)]
pd.DataFrame({"feature": FEATURES, "importance": np.mean(scores, axis=0)}).sort_values(
    "importance", ascending=False).to_csv(HERE / "importance.csv", index=False)

joblib.dump({"models": saved, "name": best, "features": FEATURES,
             "low": low, "high": high}, HERE / "model.joblib")
print("Saved model.joblib, results.csv, predicted_vs_actual.png")
