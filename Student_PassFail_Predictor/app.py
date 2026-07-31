"""
Student Pass/Fail Prediction Web App
Flask + Logistic Regression
"""

import pickle
import numpy as np
from flask import Flask, render_template, request

app = Flask(__name__)

with open("model/model.pkl", "rb") as f:
    model = pickle.load(f)
with open("model/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    form_data  = {}

    if request.method == "POST":
        try:
            study_hours  = float(request.form["study_hours"])
            attendance   = float(request.form["attendance"])
            prev_score   = float(request.form["prev_score"])
            assignments  = float(request.form["assignments"])
            sleep_hours  = float(request.form["sleep_hours"])

            form_data = {
                "study_hours": study_hours,
                "attendance":  attendance,
                "prev_score":  prev_score,
                "assignments": assignments,
                "sleep_hours": sleep_hours,
            }

            features = np.array([[study_hours, attendance, prev_score, assignments, sleep_hours]])
            features_scaled = scaler.transform(features)

            pred  = model.predict(features_scaled)[0]
            proba = model.predict_proba(features_scaled)[0]

            prediction = "Pass" if pred == 1 else "Fail"
            confidence = round(max(proba) * 100, 1)

        except Exception as e:
            prediction = f"Error: {str(e)}"

    return render_template("index.html", prediction=prediction, confidence=confidence, form_data=form_data)

if __name__ == "__main__":
    app.run(debug=True)