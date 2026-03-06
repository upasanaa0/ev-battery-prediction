"""
Loads the trained model and runs predictions.
Run: python models/predict.py   (runs a demo prediction)
"""

import os, joblib
import pandas as pd

MODEL_PATH = "models/ev_model.pkl"

FEATURES = [
    "distance_km", "avg_speed_kmph", "traffic_density", "stop_count",
    "elevation_gain_m", "temperature_c", "ac_usage", "vehicle_load_kg",
    "battery_capacity_kwh", "battery_level_start",
]


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at '{MODEL_PATH}'.\n"
            "  Run:  python models/train_model.py  first."
        )
    return joblib.load(MODEL_PATH)


def predict(
    distance_km: float,
    avg_speed_kmph: float,
    traffic_density: float,
    stop_count: int,
    elevation_gain_m: float,
    temperature_c: float,
    ac_usage: int,
    vehicle_load_kg: float,
    battery_capacity_kwh: float,
    battery_level_start: float,
    model=None,
) -> dict:
    """
    Predict battery consumption and remaining range for a single trip.
    All parameters match the feature names in the dataset.
    """
    if model is None:
        model = load_model()

    row = pd.DataFrame([{
        "distance_km": distance_km, "avg_speed_kmph": avg_speed_kmph,
        "traffic_density": traffic_density, "stop_count": stop_count,
        "elevation_gain_m": elevation_gain_m, "temperature_c": temperature_c,
        "ac_usage": ac_usage, "vehicle_load_kg": vehicle_load_kg,
        "battery_capacity_kwh": battery_capacity_kwh,
        "battery_level_start": battery_level_start,
    }])

    consumed       = max(0.0, float(model.predict(row[FEATURES])[0]))
    available      = battery_level_start * battery_capacity_kwh
    remaining_kwh  = max(0.0, available - consumed)
    eff            = consumed / max(distance_km, 0.1)         # kWh per km
    remaining_km   = remaining_kwh / max(eff, 0.01)
    soc_after      = remaining_kwh / battery_capacity_kwh

    traffic_label = (
        "Light"    if traffic_density < 0.25 else
        "Moderate" if traffic_density < 0.55 else
        "Heavy"    if traffic_density < 0.80 else "Severe"
    )

    return {
        "distance_km":           round(distance_km, 2),
        "battery_consumed_kwh":  round(consumed, 3),
        "remaining_range_km":    round(remaining_km, 1),
        "soc_before_pct":        round(battery_level_start * 100, 1),
        "soc_after_pct":         round(soc_after * 100, 1),
        "efficiency_kwh_per_km": round(eff, 4),
        "traffic_label":         traffic_label,
        "can_complete_trip":     available >= consumed,
    }


if __name__ == "__main__":
    result = predict(
        distance_km=25.0, avg_speed_kmph=40.0, traffic_density=0.45,
        stop_count=8, elevation_gain_m=30.0, temperature_c=32.0,
        ac_usage=1, vehicle_load_kg=180.0,
        battery_capacity_kwh=57.5, battery_level_start=0.75,
    )
    print("\n EV Battery Prediction")
    print("─" * 38)
    for k, v in result.items():
        print(f"  {k:<28}: {v}")