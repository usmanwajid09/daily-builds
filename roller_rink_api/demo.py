import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from roller_rink_api.roller_rink_api import create_app

client = create_app().test_client()
print("skates:", client.post("/skates", json={"size": 42, "stock": 3}).get_json())
print("skates:", client.post("/skates", json={"size": 38, "stock": 5}).get_json())
s = client.post("/sessions", json={"date": "2026-12-20", "start_hour": 18,
                                   "hours": 2, "capacity": 50, "theme": "disco night"})
print("session:", s.get_json())
b = client.post("/bookings", json={"session_id": 1, "customer": "Usman",
                                   "tickets": 4, "skate_rentals": 3, "skate_size": 42})
print("booking:", b.get_json())
out = client.post("/bookings", json={"session_id": 1, "customer": "Ali",
                                     "tickets": 2, "skate_rentals": 1, "skate_size": 42})
print("out-of-stock size status:", out.status_code, out.get_json())
print("session after:", client.get("/sessions/1").get_json())
print("revenue:", client.get("/revenue").get_json())
