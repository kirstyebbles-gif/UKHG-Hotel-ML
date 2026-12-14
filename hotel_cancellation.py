
import pandas as pd

# Example hotel booking dataset
data = {
    "lead_time": [
        10, 30, 90, 5, 120, 15, 60, 200, 7, 45,
        100, 20, 150, 3, 80, 25, 110, 12, 180, 35,
        8, 70, 130, 18, 55, 160, 4, 95, 40, 140
    ],
    "previous_cancellations": [
        0, 0, 1, 0, 2, 0, 0, 1, 0, 0,
        1, 0, 2, 0, 0, 0, 1, 0, 2, 0,
        0, 1, 0, 0, 0, 2, 0, 1, 0, 1
    ],
    "special_requests": [
        2, 1, 0, 3, 0, 2, 1, 0, 3, 1,
        0, 2, 0, 3, 1, 2, 0, 3, 0, 1,
        3, 0, 1, 2, 1, 0, 3, 0, 2, 0
    ],
    "is_canceled": [
        0, 0, 1, 0, 1, 0, 0, 1, 0, 0,
        1, 0, 1, 0, 0, 0, 1, 0, 1, 0,
        0, 1, 0, 0, 0, 1, 0, 1, 0, 1
    ]
}

df = pd.DataFrame(data)

print("UKHG Hotel Booking Dataset")
print(df.head())

print("\nDataset information:")
print(df.info())

print("\nCancellation distribution:")
print(df["is_canceled"].value_counts())


from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Select the input features
X = df[[
    "lead_time",
    "previous_cancellations",
    "special_requests"
]]

# Select the outcome we want to predict
y = df["is_canceled"]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create the machine-learning model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)

# Train the model
model.fit(X_train, y_train)

print("\nMachine-learning model trained successfully!")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))


# Make predictions using the test data
y_pred = model.predict(X_test)

# Calculate model accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL EVALUATION")
print("-------------------------")
print(f"Model accuracy: {accuracy * 100:.2f}%")

# Display classification report
print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))

import joblib

# Save the trained model
joblib.dump(model, "hotel_cancellation_model.pkl")

print("\nModel saved successfully!")
print("File: hotel_cancellation_model.pkl")


# Load the saved machine-learning model
loaded_model = joblib.load("hotel_cancellation_model.pkl")

# Example new hotel booking
new_booking = pd.DataFrame([{
    "lead_time": 100,
    "previous_cancellations": 1,
    "special_requests": 0
}])

# Predict cancellation
prediction = loaded_model.predict(new_booking)

# Calculate cancellation probability
probability = loaded_model.predict_proba(new_booking)[0][1]

print("\nNEW BOOKING PREDICTION")
print("-------------------------")

if prediction[0] == 1:
    print("Prediction: Booking likely to be cancelled")
else:
    print("Prediction: Booking likely to be retained")

print(f"Estimated cancellation probability: {probability * 100:.2f}%")


import matplotlib.pyplot as plt

# Count cancelled and non-cancelled bookings
cancellation_counts = df["is_canceled"].value_counts().sort_index()

# Create graph
plt.figure(figsize=(7, 5))

plt.bar(
    ["Not Cancelled", "Cancelled"],
    [
        cancellation_counts.get(0, 0),
        cancellation_counts.get(1, 0)
    ]
)

plt.title("UKHG Hotel Booking Cancellation Distribution")
plt.xlabel("Booking Status")
plt.ylabel("Number of Bookings")

plt.tight_layout()

# Save graph
plt.savefig("cancellation_distribution.png")

plt.show()

print("\nCancellation graph saved successfully!")


# Display feature importance
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE")
print("-------------------------")
print(importance.to_string(index=False))


# Visualise feature importance
plt.figure(figsize=(7, 5))

plt.bar(
    importance["Feature"],
    importance["Importance"]
)

plt.title("UKHG Hotel Booking Feature Importance")
plt.xlabel("Booking Features")
plt.ylabel("Importance Score")

plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig("feature_importance.png")
plt.show()

print("\nFeature importance graph saved successfully!")
