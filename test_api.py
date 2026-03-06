import requests, json

r = requests.post('http://127.0.0.1:5000/predict', json={
    'distance_km': 25.0,
    'avg_speed_kmph': 40.0,
    'traffic_density': 0.45,
    'stop_count': 8,
    'elevation_gain_m': 30.0,
    'temperature_c': 32.0,
    'ac_usage': 1,
    'vehicle_load_kg': 180.0,
    'battery_capacity_kwh': 57.5,
    'battery_level_start': 0.75
})

print(json.dumps(r.json(), indent=2))
