import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from campsite_api.campsite_api import create_app

client = create_app().test_client()
print("pitch:", client.post("/pitches", json={"name": "Lakeside 1", "capacity": 6, "price_per_night": 35, "electric_hookup": True}).get_json())
print("pitch:", client.post("/pitches", json={"name": "Woodland 2", "capacity": 4, "price_per_night": 25}).get_json())
print("booking:", client.post("/bookings", json={"pitch_id": 1, "guest": "Usman", "check_in": "2026-12-24", "check_out": "2026-12-27", "guests": 4}).get_json())
print("booking:", client.post("/bookings", json={"pitch_id": 2, "guest": "Ali", "check_in": "2026-12-24", "check_out": "2026-12-26", "guests": 2}).get_json())
over = client.post("/bookings", json={"pitch_id": 1, "guest": "Sara", "check_in": "2026-12-26", "check_out": "2026-12-28", "guests": 2})
print("overlap status:", over.status_code, over.get_json())
print("pitch after:", client.get("/pitches/1").get_json())
print("revenue:", client.get("/revenue").get_json())
