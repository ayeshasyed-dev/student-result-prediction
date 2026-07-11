# Student Result Prediction System
# Streamlit Web Application

import streamlit as st
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns



# Load trained model and scaler

model = pickle.load(
    open("model.pkl", "rb")
)

scaler = pickle.load(
    open("scaler.pkl", "rb")
)


# Load dataset for graphs

df = pd.read_csv(
    "student_data.csv"
)



# App Title

st.title("🎓 Student Result Prediction System")

st.write(
    "Predict whether a student will PASS or FAIL using Machine Learning"
)



# Sidebar Menu

menu = st.sidebar.selectbox(
    "Select Option",
    [
        "Predict Result",
        "Data Analysis",
        "Model Information"
    ]
)



# ---------------- Prediction Page ----------------

if menu == "Predict Result":

    st.header("Enter Student Details")


    hours = st.slider(
        "Study Hours per Day",
        1,
        12
    )


    attendance = st.slider(
        "Attendance Percentage",
        40,
        100
    )


    marks = st.slider(
        "Previous Exam Marks",
        30,
        100
    )


    assignments = st.slider(
        "Assignments Completed",
        0,
        10
    )


    sleep = st.slider(
        "Sleep Hours",
        4,
        10
    )


    if st.button("Predict Result"):


        input_data = np.array(
            [
                [
                hours,
                attendance,
                marks,
                assignments,
                sleep
                ]
            ]
        )


        # Scaling input

        input_scaled = scaler.transform(
            input_data
        )


        # Prediction

        prediction = model.predict(
            input_scaled
        )


        probability = model.predict_proba(
            input_scaled
        )



        if prediction[0] == 1:

            st.success(
                "Student Result: PASS ✅"
            )

            st.write(
                "Pass Probability:",
                round(probability[0][1]*100,2),
                "%"
            )


        else:

            st.error(
                "Student Result: FAIL ❌"
            )

            st.write(
                "Fail Probability:",
                round(probability[0][0]*100,2),
                "%"
            )



# ---------------- Data Analysis Page ----------------

elif menu == "Data Analysis":

    st.header("Student Data Analysis")


    st.subheader(
        "Study Hours vs Previous Marks"
    )


    fig, ax = plt.subplots()

    sns.scatterplot(
        data=df,
        x="Hours_Study",
        y="Previous_Marks",
        hue="Result",
        ax=ax
    )

    st.pyplot(fig)



    st.subheader(
        "Pass and Fail Distribution"
    )


    fig, ax = plt.subplots()

    df["Result"].value_counts().plot(
        kind="pie",
        autopct="%1.1f%%",
        ax=ax
    )

    st.pyplot(fig)



# ---------------- Model Information ----------------

else:

    st.header(
        "Machine Learning Details"
    )


    st.write(
        """
        Algorithm Used:
        
        Logistic Regression


        Features Used:

        • Study Hours
        • Attendance
        • Previous Marks
        • Assignments Completed
        • Sleep Hours


        Output:

        1 → PASS

        0 → FAIL
        """
    )