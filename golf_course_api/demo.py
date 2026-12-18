import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from golf_course_api.golf_course_api import create_app

client = create_app().test_client()
print("tee time:", client.post("/tee-times", json={"date": "2026-12-26", "start_time": "08:00", "holes": 18, "green_fee": 45}).get_json())
print("tee time:", client.post("/tee-times", json={"date": "2026-12-26", "start_time": "08:10", "holes": 18, "green_fee": 45}).get_json())
print("tee time:", client.post("/tee-times", json={"date": "2026-12-27", "start_time": "09:00", "holes": 9, "green_fee": 25}).get_json())
print("booking:", client.post("/bookings", json={"tee_time_id": 1, "player": "Usman", "party_size": 4}).get_json())
print("booking:", client.post("/bookings", json={"tee_time_id": 2, "player": "Ali", "party_size": 2}).get_json())
clash = client.post("/bookings", json={"tee_time_id": 1, "player": "Sara", "party_size": 2})
print("clash status:", clash.status_code, clash.get_json())
print("available:", client.get("/tee-times?date=2026-12-26&available=true").get_json())
print("daily revenue:", client.get("/revenue?date=2026-12-26").get_json())
print("revenue:", client.get("/revenue").get_json())
