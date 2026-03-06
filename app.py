"""
Flask REST API — serves EV battery predictions.
Start: python app.py
URL:   http://127.0.0.1:5000
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
from models.predict import load_model, predict
from utils.traffic_api import get_route_data, estimate_stop_count

app   = Flask(__name__)
CORS(app)
model = None


@app.before_request
def _load():
    global model
    if model is None:
        model = load_model()


@app.get("/")
def index():
    return jsonify({
        "project": "EV Battery Consumption & Range Prediction",
        "endpoints": {
            "POST /predict":       "Predict from manual feature inputs",
            "POST /predict-route": "Predict via origin/destination (needs Maps key)",
            "GET  /health":        "Health check",
        }
    })


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None})


@app.post("/predict")
def predict_manual():
    """
    Send all 10 features as JSON → returns prediction.

    Example body:
    {
        "distance_km": 25.0,
        "avg_speed_kmph": 40.0,
        "traffic_density": 0.45,
        "stop_count": 8,
        "elevation_gain_m": 30.0,
        "temperature_c": 32.0,
        "ac_usage": 1,
        "vehicle_load_kg": 180.0,
        "battery_capacity_kwh": 57.5,
        "battery_level_start": 0.75
    }
    """
    body = request.get_json()
    if not body:
        return jsonify({"error": "JSON body required"}), 400

    required = [
        "distance_km", "avg_speed_kmph", "traffic_density", "stop_count",
        "elevation_gain_m", "temperature_c", "ac_usage",
        "vehicle_load_kg", "battery_capacity_kwh", "battery_level_start",
    ]
    missing = [f for f in required if f not in body]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    try:
        result = predict(
            distance_km          = float(body["distance_km"]),
            avg_speed_kmph       = float(body["avg_speed_kmph"]),
            traffic_density      = float(body["traffic_density"]),
            stop_count           = int(body["stop_count"]),
            elevation_gain_m     = float(body["elevation_gain_m"]),
            temperature_c        = float(body["temperature_c"]),
            ac_usage             = int(body["ac_usage"]),
            vehicle_load_kg      = float(body["vehicle_load_kg"]),
            battery_capacity_kwh = float(body["battery_capacity_kwh"]),
            battery_level_start  = float(body["battery_level_start"]),
            model                = model,
        )
        return jsonify({"success": True, "prediction": result})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.post("/predict-route")
def predict_route():
    """
    Send origin + destination strings → fetches live traffic → predicts.

    Example body:
    {
        "origin": "Chennai Central",
        "destination": "Chennai Airport",
        "temperature_c": 32.0,
        "ac_usage": 1,
        "vehicle_load_kg": 180.0,
        "battery_capacity_kwh": 57.5,
        "battery_level_start": 0.75,
        "elevation_gain_m": 0.0
    }
    """
    body = request.get_json()
    if not body or "origin" not in body or "destination" not in body:
        return jsonify({"error": "'origin' and 'destination' required"}), 400

    try:
        route      = get_route_data(body["origin"], body["destination"])
        stop_count = estimate_stop_count(route["distance_km"], route["traffic_density"])

        result = predict(
            distance_km          = route["distance_km"],
            avg_speed_kmph       = route["avg_speed_kmph"],
            traffic_density      = route["traffic_density"],
            stop_count           = stop_count,
            elevation_gain_m     = float(body.get("elevation_gain_m", 0)),
            temperature_c        = float(body.get("temperature_c", 25)),
            ac_usage             = int(body.get("ac_usage", 0)),
            vehicle_load_kg      = float(body.get("vehicle_load_kg", 150)),
            battery_capacity_kwh = float(body.get("battery_capacity_kwh", 57.5)),
            battery_level_start  = float(body.get("battery_level_start", 0.8)),
            model                = model,
        )
        return jsonify({"success": True, "route_info": route, "prediction": result})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("🚗 EV Battery API → http://127.0.0.1:5000")
    app.run(debug=True, host="0.0.0.0", port=5000)