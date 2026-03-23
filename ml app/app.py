from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    area = float(request.form["area"])
    prediction = model.predict([[area]])
    return render_template("index.html", result=prediction[0])

app.run(host="0.0.0.0", port=5000)