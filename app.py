
from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load the trained machine-learning model
model = joblib.load("hotel_cancellation_model.pkl")


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    probability = None

    if request.method == "POST":
        lead_time = int(request.form["lead_time"])
        previous_cancellations = int(
            request.form["previous_cancellations"]
        )
        special_requests = int(
            request.form["special_requests"]
        )

        booking = pd.DataFrame([{
            "lead_time": lead_time,
            "previous_cancellations": previous_cancellations,
            "special_requests": special_requests
        }])

        result = model.predict(booking)[0]
        probability = model.predict_proba(booking)[0][1] * 100

        if result == 1:
            prediction = "Booking likely to be cancelled"
        else:
            prediction = "Booking likely to be retained"

    return render_template(
        "index.html",
        prediction=prediction,
        probability=probability
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
