
# Student Performance Prediction Project

# About the Project
This project is made to predict a student's final exam score based on different details such as study hours, attendance, previous exam marks, sleep hours, and other student information.
I used Multiple Linear Regression to train the machine learning model and FastAPI to create the prediction API. I also created a simple frontend using Streamlit.

# Dataset Information
The dataset used for this project is `student_performance_dataset.csv`.
It contains 500 student records with details like age, gender, study hours per day, attendance percentage, previous exam score, assignments completed, sleep hours, social media hours, and practice tests completed.
The model predicts the `final_exam_score`.
# Model Training
I used the following steps to train the model:
- Loaded the dataset using Pandas.
- Removed the student ID column.
- Converted gender into numerical columns.
- Split the data into 80% training data and 20% testing data.
- Trained the model using Multiple Linear Regression.
- Tested the model and calculated the evaluation metrics.

# Model Evaluation Results
The model gave the following results on the test data:
- MAE: 5.45
- MSE: 48.79
- R2 Score: 0.5883
# API Details
The project contains these three API endpoints:
- `GET /` - Checks whether the API is running.
- `POST /predict` - Takes student details and returns the predicted final exam score.
- `GET /model-info` - Shows information about the model and its evaluation results.

# How to Run the Project
# Step 1: Install the packages

```bash
python -m pip install -r requirements.txt
```
# Step 2: Train the model

```bash
python model_building.py
```
# Step 3: Start the API
```bash
python -m uvicorn app:app --reload
```

# Step 4: Test the API
Open the following link in your browser:
http://127.0.0.1:8000/docs
Use Swagger UI to test the API endpoints.

# Step 5: Run the frontend
Open another terminal and run:

```bash
python -m streamlit run frontend.py
```

# Files Used in the Project
- `model_building.py` - Contains the model training code.
- `app.py` - Contains the FastAPI code.
- `frontend.py` - Contains the Streamlit frontend code.
- `final_model.pkl` - Saved trained model.
- `input_columns.pkl` - Saved input column names.
- `student_performance_dataset.csv` - Dataset used for training.
- `requirements.txt` - List of required packages.

