"""
Fetches real-time route and traffic data from Google Maps Distance Matrix API.
Falls back to offline mock data automatically if no API key is set.
"""

import os
import requests
from dotenv import load_dotenv

load_dotenv()

GMAPS_KEY = os.getenv("GOOGLE_MAPS_API_KEY", "")
DISTANCE_MATRIX_URL = "https://maps.googleapis.com/maps/api/distancematrix/json"


def get_route_data(origin: str, destination: str) -> dict:
    """
    Fetch live route data between two location strings.
    Example: get_route_data("Chennai Central", "Chennai Airport")
    """
    if not GMAPS_KEY:
        print(" No API key — using mock data.")
        return _mock_data()

    params = {
        "origins":        origin,
        "destinations":   destination,
        "departure_time": "now",           # enables real-time traffic
        "traffic_model":  "best_guess",
        "key":            GMAPS_KEY,
    }

    resp = requests.get(DISTANCE_MATRIX_URL, params=params, timeout=10)
    resp.raise_for_status()
    data = resp.json()

    element = data["rows"][0]["elements"][0]
    if element["status"] != "OK":
        raise ValueError(f"Maps API error: {element['status']}")

    dist_m            = element["distance"]["value"]
    dur_s             = element["duration"]["value"]
    dur_traffic_s     = element.get("duration_in_traffic", {}).get("value", dur_s)

    distance_km           = dist_m / 1000
    duration_min          = dur_s / 60
    duration_traffic_min  = dur_traffic_s / 60
    avg_speed_kmph        = (distance_km / duration_traffic_min) * 60

    # 0 = free flow, 1 = standstill
    delay_ratio     = (duration_traffic_min - duration_min) / max(duration_min, 1)
    traffic_density = round(min(max(delay_ratio, 0.0), 1.0), 3)

    return {
        "distance_km":             round(distance_km, 2),
        "duration_min":            round(duration_min, 1),
        "duration_in_traffic_min": round(duration_traffic_min, 1),
        "avg_speed_kmph":          round(avg_speed_kmph, 1),
        "traffic_density":         traffic_density,
        "origin":                  data["origin_addresses"][0],
        "destination":             data["destination_addresses"][0],
    }


def estimate_stop_count(distance_km: float, traffic_density: float) -> int:
    """Heuristic: more traffic = more stop-and-go events per km."""
    return max(0, int(distance_km / 2 * (1 + traffic_density * 2)))


def _mock_data() -> dict:
    return {
        "distance_km": 22.5, "duration_min": 28.0,
        "duration_in_traffic_min": 38.0, "avg_speed_kmph": 35.5,
        "traffic_density": 0.357,
        "origin": "Mock Origin", "destination": "Mock Destination",
    }


if __name__ == "__main__":
    result = get_route_data("Chennai Central", "Chennai Airport")
    for k, v in result.items():
        print(f"  {k:<32}: {v}")