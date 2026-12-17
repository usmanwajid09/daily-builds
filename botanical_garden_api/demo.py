import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from botanical_garden_api.botanical_garden_api import create_app

client = create_app().test_client()
print("collection:", client.post("/collections", json={"name": "Rose Garden",
      "zone": "outdoor", "capacity_plants": 500}).get_json())
print("plant:", client.post("/plants", json={"species": "Rosa damascena",
      "common_name": "Damask rose", "collection_id": 1, "count": 120}).get_json())
print("collection after:", client.get("/collections/1").get_json())
print("tour:", client.post("/tours", json={"title": "Rose Walk", "guide": "Ayesha",
      "date": "2026-12-20", "start_hour": 10, "duration_hours": 2,
      "capacity": 20, "price": 8}).get_json())
clash = client.post("/tours", json={"title": "Clash", "guide": "Ayesha",
                                    "date": "2026-12-20", "start_hour": 11,
                                    "capacity": 10})
print("guide-clash tour status:", clash.status_code, clash.get_json())
print("booking:", client.post("/bookings", json={"tour_id": 1,
      "visitor": "Usman", "spots": 3}).get_json())
full = client.post("/bookings", json={"tour_id": 1, "visitor": "Ali", "spots": 50})
print("overfull booking status:", full.status_code, full.get_json())
print("revenue:", client.get("/revenue").get_json())
