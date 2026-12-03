import joblib
import pandas as pd
from sklearn import metrics
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import train_test_split

# 1. Load and combine datasets
exercise_data = pd.read_csv("exercise.csv")
calories_data_raw = pd.read_csv("calories.csv")
calories_data = pd.concat(
    [exercise_data, calories_data_raw["Calories"]], axis=1
)

# 2. Preprocess data
df = calories_data.copy()
df["Gender"] = df["Gender"].map({"male": 0, "female": 1})
df = df.drop(columns=["User_ID"])

X = df.drop(columns=["Calories"])
y = df["Calories"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Compare two regression models
models = {
    "Random Forest": RandomForestRegressor(
        n_estimators=150, max_depth=12, random_state=42, n_jobs=-1
    ),
    "HistGradientBoosting": HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.06, max_depth=8, random_state=42
    ),
}

best_name = None
best_model = None
best_r2 = -999

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    r2 = metrics.r2_score(y_test, preds)
    mae = metrics.mean_absolute_error(y_test, preds)
    print(f"{name} -> R²: {r2:.4f} | MAE: {mae:.2f} kcal")
    if r2 > best_r2:
        best_r2 = r2
        best_name = name
        best_model = model

# 4. Save the best model
joblib.dump(best_model, "calories_model.joblib")
print(f"\nSaved best model ({best_name}) to calories_model.joblib")