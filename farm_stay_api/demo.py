import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from farm_stay_api.farm_stay_api import create_app

client = create_app().test_client()
print("cottage:", client.post("/cottages", json={"name": "Orchard Cottage", "farm": "Sunny Acres", "capacity": 4, "bedrooms": 2, "price_per_night": 120, "pets_allowed": True}).get_json())
print("cottage:", client.post("/cottages", json={"name": "Barn Loft", "farm": "Sunny Acres", "capacity": 2, "bedrooms": 1, "price_per_night": 90}).get_json())
print("booking:", client.post("/bookings", json={"cottage_id": 1, "guest": "Usman", "check_in": "2026-12-24", "check_out": "2026-12-27", "guests": 2, "breakfast": True}).get_json())
print("booking:", client.post("/bookings", json={"cottage_id": 2, "guest": "Ali", "check_in": "2026-12-24", "check_out": "2026-12-26", "guests": 2}).get_json())
clash = client.post("/bookings", json={"cottage_id": 1, "guest": "Sara", "check_in": "2026-12-25", "check_out": "2026-12-26", "guests": 1})
print("overlap status:", clash.status_code, clash.get_json())
print("cottage after:", client.get("/cottages/1").get_json())
print("revenue:", client.get("/revenue").get_json())
