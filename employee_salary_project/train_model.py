import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_PATH = "employee_salaries.csv"
MODEL_PATH = "salary_model.joblib"

df = pd.read_csv(DATA_PATH)
required = {"Age", "YearsExperience", "EducationLevel", "Salary"}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Missing required columns: {sorted(missing)}")

X = pd.get_dummies(
    df[["Age", "YearsExperience", "EducationLevel"]],
    columns=["EducationLevel"],
    dtype=int
)
y = df["Salary"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)

metrics = {
    "r2": float(r2_score(y_test, predictions)),
    "mae": float(mean_absolute_error(y_test, predictions)),
    "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
    "feature_columns": list(X.columns)
}

joblib.dump(
    {"model": model, "feature_columns": list(X.columns), "metrics": metrics},
    MODEL_PATH
)

print("Model trained and saved to", MODEL_PATH)
print(f"R²:   {metrics['r2']:.3f}")
print(f"MAE:  {metrics['mae']:,.0f}")
print(f"RMSE: {metrics['rmse']:,.0f}")
