import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from planetarium_api.planetarium_api import create_app

client = create_app().test_client()
print("show:", client.post("/shows", json={"title": "Journey to Mars",
      "date": "2026-12-20", "start_hour": 18, "duration_minutes": 45,
      "seats": 80, "price": 12}).get_json())
print("show:", client.post("/shows", json={"title": "Black Holes",
      "date": "2026-12-20", "start_hour": 19, "start_minute": 30,
      "duration_minutes": 60, "seats": 80, "price": 15}).get_json())
clash = client.post("/shows", json={"title": "Clash", "date": "2026-12-20",
                                    "start_hour": 18, "start_minute": 30, "seats": 10})
print("clashing show status:", clash.status_code, clash.get_json())
print("booking:", client.post("/bookings", json={"show_id": 1,
      "customer": "Usman", "seats": 4}).get_json())
full = client.post("/bookings", json={"show_id": 1, "customer": "Ali", "seats": 100})
print("overfull booking status:", full.status_code, full.get_json())
print("schedule:", client.get("/schedule?date=2026-12-20").get_json())
print("revenue:", client.get("/revenue").get_json())
