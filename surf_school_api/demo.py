import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from surf_school_api.surf_school_api import create_app

client = create_app().test_client()
print("lesson:", client.post("/lessons", json={"title": "First Waves", "instructor": "Kai", "date": "2026-12-20", "start_hour": 9, "duration_hours": 2, "capacity": 8, "price": 60}).get_json())
print("lesson:", client.post("/lessons", json={"title": "Reef Break", "instructor": "Kai", "date": "2026-12-20", "start_hour": 14, "duration_hours": 3, "capacity": 6, "price": 90, "level": "advanced", "min_age": 14}).get_json())
print("booking:", client.post("/bookings", json={"lesson_id": 1, "customer": "Usman", "seats": 2, "youngest_age": 12, "wetsuit_count": 2}).get_json())
print("booking:", client.post("/bookings", json={"lesson_id": 2, "customer": "Ali", "seats": 1, "youngest_age": 20}).get_json())
young = client.post("/bookings", json={"lesson_id": 2, "customer": "Sara", "seats": 1, "youngest_age": 10})
print("under-age status:", young.status_code, young.get_json())
print("lesson after:", client.get("/lessons/1").get_json())
print("revenue:", client.get("/revenue").get_json())
