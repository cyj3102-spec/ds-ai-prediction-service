import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

# 1. Load datasets (make sure exercise.csv and calories.csv are in the same folder)
exercise_data = pd.read_csv("exercise.csv")
calories_data_raw = pd.read_csv("calories.csv")

# Merge into one table
calories_data = pd.concat(
    [exercise_data, calories_data_raw["Calories"]], axis=1
)

# 2. Clean and split data
df = calories_data.copy()
df["Gender"] = df["Gender"].map({"male": 0, "female": 1})
df = df.drop(columns=["User_ID"])

X = df.drop(columns=["Calories"])
y = df["Calories"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Train model and predict
model = XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=5,
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# 4. Print results
mae = metrics.mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(metrics.mean_squared_error(y_test, y_pred))
r2 = metrics.r2_score(y_test, y_pred)

print(f"MAE:  {mae:.2f} kcal")
print(f"RMSE: {rmse:.2f} kcal")
print(f"R²:   {r2:.4f}")

# 5. Plot results
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].scatter(y_test, y_pred, alpha=0.35, s=15)
min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())
axes[0].plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.5)
axes[0].set_title("Actual vs. Predicted Calories")
axes[0].set_xlabel("Actual Calories")
axes[0].set_ylabel("Predicted Calories")

importances = pd.Series(model.feature_importances_, index=X.columns).sort_values()
importances.plot(kind="barh", ax=axes[1])
axes[1].set_title("Feature Importance")
axes[1].set_xlabel("Importance Score")

plt.tight_layout()
plt.show()
