# Student Result Prediction
# Dataset Generation Code

import pandas as pd
import numpy as np

np.random.seed(42)


students = 500



hours_study = np.random.randint(1, 13, students)

attendance = np.random.randint(40, 101, students)

previous_marks = np.random.randint(30, 101, students)

assignments_done = np.random.randint(0, 11, students)

sleep_hours = np.random.randint(4, 11, students)



# Create DataFrame

df = pd.DataFrame({

    "Hours_Study": hours_study,

    "Attendance": attendance,

    "Previous_Marks": previous_marks,

    "Assignments_Done": assignments_done,

    "Sleep_Hours": sleep_hours

})



# Create performance score
# This decides PASS/FAIL

score = (

    df["Hours_Study"] * 5 +

    df["Attendance"] * 0.3 +

    df["Previous_Marks"] * 0.5 +

    df["Assignments_Done"] * 2 +

    df["Sleep_Hours"] * 1

)



# Create Result column

# 1 = PASS
# 0 = FAIL

df["Result"] = np.where(
    score >= 80,
    1,
    0
)



# Save dataset

df.to_csv(
    "student_data.csv",
    index=False
)



print("Dataset Created Successfully!")

print("\nFirst 5 Student Records:")
print(df.head())


print("\nDataset Information:")
print(df.info())


print("\nResult Count:")
print(df["Result"].value_counts())