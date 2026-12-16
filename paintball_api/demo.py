import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paintball_api.paintball_api import create_app

client = create_app().test_client()
print("field:", client.post("/fields", json={"name": "Woodland", "capacity": 20,
                                              "price_per_hour": 40}).get_json())
b = client.post("/bookings", json={"field_id": 1, "customer": "Usman",
                                   "date": "2026-12-20", "start_hour": 10, "hours": 2,
                                   "players": 10, "equipment_rentals": 8,
                                   "paintball_packs": 4})
print("booking:", b.get_json())
clash = client.post("/bookings", json={"field_id": 1, "customer": "Ali",
                                       "date": "2026-12-20", "start_hour": 11,
                                       "players": 6})
print("clashing booking status:", clash.status_code, clash.get_json())
big = client.post("/bookings", json={"field_id": 1, "customer": "Ali",
                                     "date": "2026-12-20", "start_hour": 14,
                                     "players": 25})
print("over-capacity status:", big.status_code, big.get_json())
print("revenue:", client.get("/revenue").get_json())
