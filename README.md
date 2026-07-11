#  Student Result Prediction System

## Overview

The Student Result Prediction System is a Machine Learning application that predicts whether a student is likely to
**Pass** or **Fail** based on academic and study-related factors.
The project uses a Logistic Regression model trained on student data and provides an interactive interface built with Streamlit.

---

##  Features

* Predicts student academic results (Pass/Fail)
* User-friendly Streamlit web interface
* Machine Learning model using Logistic Regression
* Feature scaling with StandardScaler
* Displays prediction based on user inputs
* Model saved using Pickle for future predictions

---

##  Tech Stack

* Python
* Streamlit
* Pandas
* NumPy
* Scikit-learn
* Pickle

---

##  Dataset

The model is trained using a dataset containing the following features:

* Hours_Study
* Attendance
* Previous_Marks
* Assignments_Done
* Sleep_Hours

**Target Variable**

* Result

  * 1 → Pass
  * 0 → Fail

---

##  Machine Learning Workflow

1. Load the dataset
2. Split the data into training and testing sets
3. Scale the features using StandardScaler
4. Train a Logistic Regression model
5. Evaluate the model using:

   * Accuracy
   * Precision
   * Recall
   * F1 Score
   * Confusion Matrix
6. Save the trained model and scaler using Pickle

---

## Project Structure

```text
Student_Result_prediction/
│
├── app.py
├── train_model.py
├── generate_data.py
├── student_data.csv
├── model.pkl
├── scaler.pkl
├── requirements.txt
└── README.md
```

---

##  Installation

Clone the repository:

```bash
git clone https://github.com/your-username/Student_Result_prediction.git
```

Move into the project directory:

```bash
cd Student_Result_prediction
```

Install the required packages:

```bash
pip install -r requirements.txt
```

---

##  Run the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your browser at:

```
http://localhost:8501
```

---

##  Model Performance

The model is evaluated using standard machine learning metrics:

* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix

---

##  Future Improvements

* Add more student performance parameters
* Support multiple machine learning algorithms
* Improve prediction accuracy through hyperparameter tuning
* Deploy the application online
* Store prediction history in a database

---

##  Author

**Aishha**

B.Tech Computer Science and Engineering

---

##  License

This project is developed for educational and learning purposes.
