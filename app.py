import joblib
import pandas as pd

model = joblib.load("calories_model.joblib")


def predict_calories():
    gender_input = input("Gender (male/female): ").strip().lower()
    gender = 0 if gender_input == "male" else 1
    age = float(input("Age: "))
    height = float(input("Height (cm): "))
    weight = float(input("Weight (kg): "))
    duration = float(input("Duration (minutes): "))
    heart_rate = float(input("Heart rate (bpm): "))
    body_temp = float(input("Body temp (°C): "))

    row = pd.DataFrame(
        [[gender, age, height, weight, duration, heart_rate, body_temp]],
        columns=[
            "Gender",
            "Age",
            "Height",
            "Weight",
            "Duration",
            "Heart_Rate",
            "Body_Temp",
        ],
    )
    pred = model.predict(row)[0]
    print(f"\nEstimated calories burned: {pred:.1f} kcal\n")
    return pred


def burn_rate_info():
    pred = predict_calories()
    duration = float(input("Enter workout duration again (minutes) to check burn rate: "))
    per_min = pred / duration if duration > 0 else 0
    print(f"Average burn rate: {per_min:.2f} kcal/min\n")


def goal_progress_info():
    pred = predict_calories()
    goal = float(input("Enter your daily workout calorie goal (kcal): "))
    pct = (pred / goal) * 100 if goal > 0 else 0
    print(f"Goal completion from this workout: {pct:.1f}%\n")


while True:
    print("=== Calorie Burn Helper ===")
    print("1. Predict calories burned")
    print("2. Calculate calories burned per minute")
    print("3. Check progress toward daily calorie goal")
    print("4. Exit")
    choice = input("Choose (1-4): ").strip()

    if choice == "1":
        predict_calories()
    elif choice == "2":
        burn_rate_info()
    elif choice == "3":
        goal_progress_info()
    elif choice == "4":
        break
    else:
        print("Pick 1, 2, 3, or 4.\n")
