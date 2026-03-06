"""
Generates 5,000 synthetic EV trips using a physics-based battery model.

"""

import numpy as np
import pandas as pd
import os

np.random.seed(42)


def generate_ev_dataset(n_samples: int = 5000) -> pd.DataFrame:
    # ── Raw features ──────────────────────────────────────────────────────────
    distance_km          = np.random.uniform(2, 80, n_samples)
    avg_speed_kmph       = np.random.uniform(10, 120, n_samples)
    traffic_density      = np.random.beta(2, 3, n_samples)      # skewed lighter
    stop_count           = (distance_km / 2 * traffic_density
                            * np.random.uniform(0.5, 2, n_samples)).astype(int)
    elevation_gain_m     = np.random.normal(0, 100, n_samples)
    temperature_c        = np.random.normal(25, 12, n_samples)
    ac_usage             = (temperature_c > 28).astype(int)
    vehicle_load_kg      = np.random.uniform(70, 500, n_samples)
    battery_capacity_kwh = np.random.choice([40, 57.5, 75, 100], n_samples)
    battery_level_start  = np.random.uniform(0.2, 1.0, n_samples)

    # ── Physics-based consumption model ───────────────────────────────────────
    base_consumption  = distance_km * 0.15                        # ~15 kWh/100km
    traffic_penalty   = traffic_density * distance_km * 0.06
    stop_penalty      = stop_count * 0.02
    elevation_penalty = (elevation_gain_m / 1000) * 2.5
    temp_penalty      = np.abs(temperature_c - 20) * 0.003 * distance_km
    ac_penalty        = ac_usage * distance_km * 0.02
    load_penalty      = (vehicle_load_kg / 1000) * distance_km * 0.05

    speed_factor = np.where(
        avg_speed_kmph < 40,
        1.1 - avg_speed_kmph * 0.005,
        1.0 + (avg_speed_kmph - 70) * 0.004,
    )
    speed_factor  = np.clip(speed_factor, 0.9, 1.5)
    speed_penalty = (speed_factor - 1) * base_consumption

    battery_consumed_kwh = (
        base_consumption + traffic_penalty + stop_penalty
        + elevation_penalty + temp_penalty + ac_penalty
        + load_penalty + speed_penalty
        + np.random.normal(0, 0.3, n_samples)                    # sensor noise
    )
    battery_consumed_kwh = np.clip(battery_consumed_kwh, 0.5, None)

    # ── Remaining range ───────────────────────────────────────────────────────
    battery_available  = battery_level_start * battery_capacity_kwh
    battery_remaining  = np.clip(battery_available - battery_consumed_kwh, 0, None)
    kwh_per_km         = battery_consumed_kwh / distance_km
    remaining_range_km = np.clip(battery_remaining / (kwh_per_km + 1e-6), 0, 600)

    return pd.DataFrame({
        "distance_km":           np.round(distance_km, 2),
        "avg_speed_kmph":        np.round(avg_speed_kmph, 1),
        "traffic_density":       np.round(traffic_density, 3),
        "stop_count":            stop_count,
        "elevation_gain_m":      np.round(elevation_gain_m, 1),
        "temperature_c":         np.round(temperature_c, 1),
        "ac_usage":              ac_usage,
        "vehicle_load_kg":       np.round(vehicle_load_kg, 1),
        "battery_capacity_kwh":  battery_capacity_kwh,
        "battery_level_start":   np.round(battery_level_start, 3),
        "battery_consumed_kwh":  np.round(battery_consumed_kwh, 3),
        "remaining_range_km":    np.round(remaining_range_km, 1),
    })


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = generate_ev_dataset(5000)
    df.to_csv("data/ev_dataset.csv", index=False)
    print(f"Saved {len(df)} rows → data/ev_dataset.csv")
    print(df.describe().round(2).to_string())