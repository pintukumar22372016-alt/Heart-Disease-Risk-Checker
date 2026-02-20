from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load("model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    # Fixed feature order (7 features)
    features = [
        float(request.form["age"]),
        float(request.form["sex"]),
        float(request.form["trestbps"]),
        float(request.form["chol"]),
        float(request.form["thalach"]),
        float(request.form["fbs"]),
        float(request.form["exang"]),
    ]

    prediction = model.predict([features])[0]
    probability = model.predict_proba([features])[0][1] * 100

    if prediction == 1:
        result = "High Risk of Heart Disease"
        color = "red"
        advice = "⚠ Please consult a cardiologist and maintain a healthy lifestyle."
    else:
        result = "Low Risk of Heart Disease"
        color = "green"
        advice = "✅ Keep maintaining a healthy diet and regular exercise."

    return render_template(
        "result.html",
        result=result,
        probability=round(probability, 2),
        color=color,
        advice=advice
    )

if __name__ == "__main__":
    app.run(debug=True)
