import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from trampoline_park_api.trampoline_park_api import create_app

client = create_app().test_client()
print("slot:", client.post("/slots", json={"date": "2026-12-20", "start_hour": 14, "capacity": 30}).get_json())
print("booking:", client.post("/bookings", json={"slot_id": 1, "customer": "Usman", "jumpers": 4, "grip_socks": 2}).get_json())
print("party:", client.post("/party-bookings", json={"slot_id": 1, "customer": "Sara", "jumpers": 12}).get_json())
full = client.post("/bookings", json={"slot_id": 1, "customer": "Ali", "jumpers": 20})
print("over-capacity status:", full.status_code, full.get_json())
print("slot now:", client.get("/slots/1").get_json())
print("revenue:", client.get("/revenue").get_json())
