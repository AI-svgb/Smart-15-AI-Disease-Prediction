from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load AI model
model = joblib.load("disease_model.pkl")

# Load symptom names
symptoms = joblib.load("symptom.pkl")

# Check symptom count
if len(symptoms) != 15:
    raise ValueError("Expected exactly 15 symptoms!")


@app.route("/")
def home():
    return render_template("index.html", symptoms=symptoms, prediction=None)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        input_data = []
        for symptom in symptoms:
            value = int(request.form[symptom])
            input_data.append(value)

        if any(value not in [0, 1] for value in input_data):
            raise ValueError("Invalid symptom selection")

        prediction = model.predict([input_data])[0]
        return render_template(
            "index.html", symptoms=symptoms, prediction=prediction
        )

    except Exception as e:
        return render_template(
            "index.html", symptoms=symptoms, prediction=None, error=str(e)
        )


if __name__ == "__main__":
 app.run(host="0.0.0.0", port=5000, debug=True)
