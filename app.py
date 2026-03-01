import logging
import uuid
from datetime import datetime
from flask import Flask, render_template, request, jsonify
import numpy as np
import joblib

app = Flask(__name__)

# === Logging Configuration ===
logging.basicConfig(
    filename="logs/prediction.log",
    level=logging.INFO,
    format="%(asctime)s - %(message)s"
)

# === Load Model (Production Style) ===
model = joblib.load("models/model.pkl")

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        age = float(request.form["age"])
        income = float(request.form["income"])
        loan = float(request.form["loan"])

        # === Basic Validation Rules ===
        if age <= 0:
            return render_template("home.html", error="Age must be greater than 0")

        if income <= 0:
            return render_template("home.html", error="Income must be greater than 0")

        if loan <= 0:
            return render_template("home.html", error="Loan amount must be greater than 0")

        if loan > income * 20:
            return render_template("home.html", error="Loan amount unrealistic compared to income")

        features = np.array([[age, income, loan]])
        probability = model.predict_proba(features)[0][1]

        # === Risk Categorization ===
        if probability < 0.3:
            risk = "LOW RISK"
        elif probability < 0.6:
            risk = "MEDIUM RISK"
        else:
            risk = "HIGH RISK"

        logging.info(
            f"WEB | Age={age}, Income={income}, Loan={loan}, PD={round(probability,4)}, Risk={risk}"
            )
        
        return render_template("result.html",
                               age=age,
                               income=income,
                               loan=loan,
                               probability=round(probability, 4),
                               risk=risk)

    except Exception as e:
        return render_template("home.html", error="Invalid input format")

@app.route("/api/v1/predict", methods=["POST"])
def api_predict():
    try:
        data = request.get_json()

        transaction_id = str(uuid.uuid4())[:8]
        timestamp = datetime.utcnow().isoformat()

        age = float(data["age"])
        income = float(data["income"])
        loan = float(data["loan"])

        if age <= 0 or income <= 0 or loan <= 0:
            return jsonify({
                "transaction_id": transaction_id,
                "timestamp": timestamp,
                "error": "All inputs must be greater than 0"
            }), 400

        features = np.array([[age, income, loan]])
        probability = model.predict_proba(features)[0][1]

        if probability < 0.3:
            risk = "LOW RISK"
        elif probability < 0.6:
            risk = "MEDIUM RISK"
        else:
            risk = "HIGH RISK"

        # Logging with transaction ID
        logging.info(
            f"API | TX={transaction_id} | Age={age}, Income={income}, Loan={loan}, PD={round(probability,4)}, Risk={risk}"
        )

        return jsonify({
            "transaction_id": transaction_id,
            "timestamp": timestamp,
            "probability": round(float(probability), 4),
            "risk": risk
        })

    except Exception:
        return jsonify({
            "error": "Invalid input format"
        }), 400

if __name__ == "__main__":
    app.run(debug=False)