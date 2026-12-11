
from flask import Flask, render_template, request
import pickle
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static")
)

MODEL_PATH = os.path.join(BASE_DIR, "models", "wine_quality_model.pkl")

with open(MODEL_PATH, "rb") as file:
    model, scaler = pickle.load(file)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        feature_names = [
            "fixed_acidity",
            "volatile_acidity",
            "citric_acid",
            "residual_sugar",
            "chlorides",
            "free_sulfur_dioxide",
            "total_sulfur_dioxide",
            "density",
            "ph",
            "sulphates",
            "alcohol"
        ]

        input_values = [
            float(request.form[name]) for name in feature_names
        ]

        input_data = np.array([input_values])

        scaled_data = scaler.transform(input_data)
        prediction = model.predict(scaled_data)

        return render_template(
            "index.html",
            prediction_text=f"Predicted Wine Quality: {prediction[0]}"
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction_text=f"Error: {str(e)}"
        )


if __name__ == "__main__":
    app.run(debug=True)
