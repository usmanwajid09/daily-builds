import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bowling_alley_api.bowling_alley_api import create_app

client = create_app().test_client()
for n in (1, 2):
    print("lane:", client.post("/lanes", json={"number": n}).get_json())
b = client.post("/bookings", json={"lane_id": 1, "customer": "Usman", "date": "2026-12-20",
                                   "start_hour": 18, "games": 2, "players": 4, "shoe_rentals": 3})
print("booking:", b.get_json())
clash = client.post("/bookings", json={"lane_id": 1, "customer": "Ali", "date": "2026-12-20",
                                       "start_hour": 19, "games": 1, "players": 2})
print("clashing booking status:", clash.status_code, clash.get_json())
client.post("/bookings", json={"lane_id": 2, "customer": "Sara", "date": "2026-12-20",
                               "start_hour": 18, "games": 1, "players": 2})
print("revenue:", client.get("/revenue").get_json())
