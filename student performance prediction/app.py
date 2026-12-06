from fastapi import FastAPI
from pydantic import BaseModel, Field
import pandas as pd
import joblib
app = FastAPI(title="Student Performance Prediction API")
model = joblib.load("final_model.pkl")
input_columns = joblib.load("input_columns.pkl")
mae = 5.45
mse = 48.79
r2 = 0.5883
class StudentData(BaseModel):
    age: int = Field(gt=0, le=100)
    study_hours_per_day: float = Field(ge=0, le=24)
    attendance_percentage: float = Field(ge=0, le=100)
    previous_exam_score: float = Field(ge=0, le=100)
    assignments_completed_percentage: float = Field(ge=0, le=100)
    sleep_hours: float = Field(ge=0, le=24)
    social_media_hours: float = Field(ge=0, le=24)
    practice_tests_completed: int = Field(ge=0)
    gender: str
@app.get("/")
def home():
    return {
        "message": "Student Performance Prediction API is running!"
    }
@app.post("/predict")
def predict_performance(student: StudentData):

    student_data = student.model_dump()

    gender = student_data.pop("gender").lower()

    if gender not in ["female", "male", "other"]:
        from fastapi import HTTPException
        raise HTTPException(
            status_code=422,
            detail="Gender must be Female, Male, or Other"
        )

    student_data["gender_Male"] = 1 if gender == "male" else 0
    student_data["gender_Other"] = 1 if gender == "other" else 0

    input_df = pd.DataFrame([student_data])

    input_df = input_df.reindex(
        columns=input_columns,
        fill_value=0
    )

    prediction = model.predict(input_df)[0]

    return {
        "predicted_final_exam_score": round(float(prediction), 2)
    }
@app.get("/model-info")
def model_info():
    return {
        "model_name": "Multiple Linear Regression",
        "target": "final_exam_score",
        "input_features": input_columns,
        "training_records": 400,
        "testing_records": 100,
        "evaluation_metrics": {
            "MAE": mae,
            "MSE": mse,
            "R2_score": r2
        }
    }


