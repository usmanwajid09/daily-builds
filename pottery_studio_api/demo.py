import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pottery_studio_api.pottery_studio_api import create_app

client = create_app().test_client()
print("workshop:", client.post("/workshops", json={"title": "Wheel Basics", "instructor": "Maya", "date": "2026-12-20", "start_hour": 10, "duration_hours": 3, "wheels": 8, "price": 45}).get_json())
print("workshop:", client.post("/workshops", json={"title": "Glazing Night", "instructor": "Maya", "date": "2026-12-20", "start_hour": 18, "duration_hours": 2, "wheels": 6, "price": 30, "level": "intermediate"}).get_json())
print("booking:", client.post("/bookings", json={"workshop_id": 1, "customer": "Usman", "seats": 2}).get_json())
print("booking:", client.post("/bookings", json={"workshop_id": 2, "customer": "Ali", "seats": 3}).get_json())
clash = client.post("/workshops", json={"title": "Clash", "instructor": "Maya", "date": "2026-12-20", "start_hour": 12, "duration_hours": 2, "wheels": 4, "price": 20})
print("instructor clash status:", clash.status_code, clash.get_json())
print("workshop after:", client.get("/workshops/1").get_json())
print("revenue:", client.get("/revenue").get_json())
