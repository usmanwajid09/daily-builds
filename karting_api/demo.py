import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from karting_api.karting_api import create_app

client = create_app().test_client()
print("heat:", client.post("/heats", json={"title": "Morning Sprint", "date": "2026-12-20", "start_hour": 10, "duration_minutes": 30, "karts": 10, "price_per_driver": 25, "laps": 20}).get_json())
print("heat:", client.post("/heats", json={"title": "Junior Heat", "date": "2026-12-20", "start_hour": 12, "duration_minutes": 20, "karts": 8, "price_per_driver": 18, "min_height_cm": 120, "laps": 12}).get_json())
print("booking:", client.post("/bookings", json={"heat_id": 1, "customer": "Usman", "drivers": 4, "shortest_height_cm": 150}).get_json())
print("booking:", client.post("/bookings", json={"heat_id": 2, "customer": "Ali", "drivers": 2, "shortest_height_cm": 130}).get_json())
short = client.post("/bookings", json={"heat_id": 1, "customer": "Sara", "drivers": 1, "shortest_height_cm": 130})
print("too-short status:", short.status_code, short.get_json())
print("heat after:", client.get("/heats/1").get_json())
print("revenue:", client.get("/revenue").get_json())
