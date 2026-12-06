
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("student_performance_dataset.csv")

df = df.drop("student_id", axis=1)

df = pd.get_dummies(df, columns=["gender"], drop_first=True, dtype=int)

X = df.drop("final_exam_score", axis=1)
y = df["final_exam_score"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

joblib.dump(model, "final_model.pkl")

joblib.dump(X.columns.tolist(), "input_columns.pkl")

print("Model training completed successfully!")
print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)
print("Input columns:")
print(X.columns.tolist())
print("Model trained:", model)

print("MAE:", round(mae, 2))
print("MSE:", round(mse, 2))
print("R2 Score:", round(r2, 4))

print("Model saved successfully as final_model.pkl!")
print("Input columns saved successfully!")





