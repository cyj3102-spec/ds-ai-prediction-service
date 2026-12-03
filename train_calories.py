import joblib
import pandas as pd
from sklearn import metrics
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

# 1. Load datasets
exercise_data = pd.read_csv("exercise.csv")
calories_data_raw = pd.read_csv("calories.csv")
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

# 3. Train model and check score
model = XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=5,
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

r2 = metrics.r2_score(y_test, y_pred)
mae = metrics.mean_absolute_error(y_test, y_pred)
print(f"R² Score: {r2:.4f} | MAE: {mae:.2f} kcal")

# 4. Save trained model to file
joblib.dump(model, "calories_model.joblib")
print("Saved calories_model.joblib")
