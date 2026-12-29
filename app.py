from flask import Flask, render_template, request, redirect
import joblib
import numpy as np

app = Flask(__name__)
model = joblib.load("crop_model.pkl")

FIELDS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
LABELS = ["Nitrogen (N)", "Phosphorus (P)", "Potassium (K)",
          "Temperature (°C)", "Humidity (%)", "Soil pH", "Rainfall (mm)"]


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/recommend")
def recommend():
    return render_template("recommend.html")


@app.route("/how-it-works")
def how_it_works():
    return "How It Works page coming soon. <a href='/'>Back to Home</a>"


@app.route("/predict", methods=["POST"])
def predict():
    try:
        values = [float(request.form[k]) for k in FIELDS]
    except (KeyError, ValueError):
        return render_template("recommend.html", error="Please enter valid numbers in all fields.")

    probs = model.predict_proba(np.array([values]))[0]
    top3 = np.argsort(probs)[::-1][:3]
    results = [(model.classes_[i].title(), round(float(probs[i]) * 100, 1)) for i in top3]
    best_crop, best_conf = results[0]

    return render_template(
        "result.html",
        crop=best_crop,
        confidence=best_conf,
        others=results[1:],
        summary=list(zip(LABELS, values)),
    )


@app.get("/predict")
def predict_get():
    return redirect("/recommend")


if __name__ == "__main__":
    app.run(debug=True)