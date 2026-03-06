"""
End-to-end pipeline runner.
Runs: generate data → train model → demo predictions
Usage: python main.py
"""

import sys, subprocess, os

# ── 1. Generate dataset ───────────────────────────────────────────────────────
print("\n" + "═"*50)
print("  STEP 1/3 — Generating Dataset")
print("═"*50)
from data.generate_dataset import generate_ev_dataset

os.makedirs("data", exist_ok=True)
df = generate_ev_dataset(5000)
df.to_csv("data/ev_dataset.csv", index=False)
print(f"  5,000 trips saved → data/ev_dataset.csv\n")

# ── 2. Train model ────────────────────────────────────────────────────────────
print("═"*50)
print("  STEP 2/3 — Training XGBoost Model")
print("═"*50)
subprocess.run([sys.executable, "models/train_model.py"], check=True)

# ── 3. Demo predictions ───────────────────────────────────────────────────────
print("\n" + "═"*50)
print("  STEP 3/3 — Sample Predictions")
print("═"*50)
from models.predict import predict

cases = [
    {
        "label": " City commute — heavy traffic, hot day",
        "distance_km": 15.0, "avg_speed_kmph": 25.0, "traffic_density": 0.72,
        "stop_count": 14, "elevation_gain_m": 10.0, "temperature_c": 38.0,
        "ac_usage": 1, "vehicle_load_kg": 160.0,
        "battery_capacity_kwh": 40.0, "battery_level_start": 0.85,
    },
    {
        "label": " Highway trip — light traffic, mild weather",
        "distance_km": 80.0, "avg_speed_kmph": 95.0, "traffic_density": 0.15,
        "stop_count": 3, "elevation_gain_m": -50.0, "temperature_c": 22.0,
        "ac_usage": 0, "vehicle_load_kg": 200.0,
        "battery_capacity_kwh": 75.0, "battery_level_start": 0.90,
    },
    {
        "label": " Low battery — urgent short trip",
        "distance_km": 12.0, "avg_speed_kmph": 35.0, "traffic_density": 0.40,
        "stop_count": 6, "elevation_gain_m": 20.0, "temperature_c": 28.0,
        "ac_usage": 1, "vehicle_load_kg": 120.0,
        "battery_capacity_kwh": 57.5, "battery_level_start": 0.18,
    },
]

for case in cases:
    label = case.pop("label")
    r = predict(**case)
    status = " Trip feasible" if r["can_complete_trip"] else "⛽ Charge needed!"
    print(f"\n  {label}")
    print(f"    Battery consumed : {r['battery_consumed_kwh']} kWh")
    print(f"    SOC after trip   : {r['soc_after_pct']}%")
    print(f"    Remaining range  : {r['remaining_range_km']} km")
    print(f"    Traffic          : {r['traffic_label']}")
    print(f"    Status           : {status}")

print("\n\n Done! Check outputs/ for all plots.")
print(" Start the API: python app.py")