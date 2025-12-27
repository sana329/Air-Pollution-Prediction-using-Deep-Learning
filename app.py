from flask import Flask, render_template, request
import numpy as np
import pandas as pd
import pickle
import requests
import os
import json
from tensorflow.keras.models import load_model

app = Flask(__name__)

#  Load the trained model and scaler
try:
    model = load_model("trained_model.h5")
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    print(" Model & Scaler Loaded Successfully")
except Exception as e:
    print(f" Error loading model or scaler: {e}")
    model, scaler = None, None

API_KEY = "76687d805d30d61bd687d9ad406b7ed6"
HISTORY_FILE = "aqi_history.json"

#  Load AQI history if exists
if os.path.exists(HISTORY_FILE):
    with open(HISTORY_FILE, "r") as f:
        aqi_history = json.load(f)
else:
    aqi_history = {}

def load_and_normalize_csv(file):
    """Load CSV safely and normalize headers."""
    if not os.path.exists(file):
        print(f" File not found: {file}")
        return pd.DataFrame()
    try:
        df = pd.read_csv(file)
        df.columns = [c.strip().lower().replace(".", "_") for c in df.columns]
        print(f" Loaded {file} with {len(df)} rows")
        return df
    except Exception as e:
        print(f" Error loading {file}: {e}")
        return pd.DataFrame()

#  Load datasets
dataset_manual = load_and_normalize_csv("dataset.csv")
dataset_dropdown = load_and_normalize_csv("datasetmanual.csv")

def get_weather_data(city):
    try:
        url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={API_KEY}&units=metric"
        response = requests.get(url)
        if response.status_code == 200:
            data = response.json()
            return {
                "temperature": data["main"]["temp"],
                "humidity": data["main"]["humidity"],
                "wind_speed": data["wind"]["speed"]
            }
        else:
            print(f" Weather API Error: {response.status_code} for city {city}")
    except Exception as e:
        print(f" Weather API request failed: {e}")
    return {"temperature": 0, "humidity": 0, "wind_speed": 0}

def update_aqi_history(city, aqi_value):
    if city not in aqi_history:
        aqi_history[city] = []
    aqi_history[city].append(aqi_value)
    aqi_history[city] = aqi_history[city][-7:]  # Keep last 7
    with open(HISTORY_FILE, "w") as f:
        json.dump(aqi_history, f)

def get_aqi_trend(city):
    trend = aqi_history.get(city, [])
    if len(trend) < 7:
        trend = [None] * (7 - len(trend)) + trend
    return trend

@app.route("/")
def index():
    return render_template(
        "index.html",
        dataset_manual=dataset_manual.to_dict(orient="records"),
        dataset_dropdown=dataset_dropdown.to_dict(orient="records")
    )

@app.route("/predict", methods=["POST"])
def predict():
    try:
        #  Get form data safely
        pm25 = request.form.get("pm25", "").strip()
        pm10 = request.form.get("pm10", "").strip()
        no2 = request.form.get("no2", "").strip()
        co = request.form.get("co", "").strip()
        city = request.form.get("city", "").strip()

        if not all([pm25, pm10, no2, co]):
            return f" Error: Missing pollutant values (pm25={pm25}, pm10={pm10}, no2={no2}, co={co})"

        #  Convert to floats
        pm25, pm10, no2, co = map(float, [pm25, pm10, no2, co])

        #  Get weather
        weather = get_weather_data(city)

        #  Prepare input for model
        features = np.array([[pm25, pm10, no2, co,
                              weather["temperature"], weather["humidity"], weather["wind_speed"]]])
        if scaler is None or model is None:
            return " Model/Scaler not loaded. Please retrain and restart the app."

        features_scaled = scaler.transform(features)
        lstm_input = features_scaled.reshape(1, 1, features_scaled.shape[1])

        #  Predict AQI
        prediction = model.predict(lstm_input)
        predicted_aqi = round(float(prediction[0][0]), 2)

        #  Update history
        update_aqi_history(city, predicted_aqi)
        trend = get_aqi_trend(city)

        return render_template(
            "result.html",
            aqi=predicted_aqi,
            weather=weather,
            city=city,
            request=request,
            aqi_trend=trend
        )

    except Exception as e:
        return f" Prediction Error: {e}"

if __name__ == "__main__":
    app.run(debug=True)
