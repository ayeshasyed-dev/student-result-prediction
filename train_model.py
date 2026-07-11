# Student Result Prediction
# Model Training Code

import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

import pickle



# 1. Load Dataset

df = pd.read_csv("student_data.csv")


print("Dataset Loaded")
print(df.head())



# 2. Separate Features and Target

X = df.drop("Result", axis=1)

y = df["Result"]



# 3. Split Dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)



# 4. Feature Scaling

scaler = StandardScaler()


X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)



# 5. Create ML Model

model = LogisticRegression(
    max_iter=1000
)



# 6. Train Model

model.fit(
    X_train_scaled,
    y_train
)


print("Model Training Completed")



# 7. Test Model

y_pred = model.predict(
    X_test_scaled
)



# 8. Performance Metrics

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred
)

recall = recall_score(
    y_test,
    y_pred
)

f1 = f1_score(
    y_test,
    y_pred
)



print("\nModel Performance")

print("Accuracy:", accuracy)

print("Precision:", precision)

print("Recall:", recall)

print("F1 Score:", f1)


print("\nConfusion Matrix:")
print(confusion_matrix(y_test,y_pred))



# 9. Save Model and Scaler

pickle.dump(
    model,
    open("model.pkl","wb")
)


pickle.dump(
    scaler,
    open("scaler.pkl","wb")
)


print("\nModel and Scaler Saved Successfully")