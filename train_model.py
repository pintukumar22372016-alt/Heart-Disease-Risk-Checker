import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

# Load dataset
data = pd.read_csv("heart_cleveland_upload.csv")

# Select only 7 important features
X = data[[
    "age",
    "sex",
    "trestbps",
    "chol",
    "thalach",
    "fbs",
    "exang"
]]

y = data["condition"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy * 100)

# Save model
joblib.dump(model, "model.pkl")
print("New simplified model saved successfully!")
