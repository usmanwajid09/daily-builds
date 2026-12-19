import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dance_studio_api.dance_studio_api import create_app

client = create_app().test_client()
print("class:", client.post("/classes", json={"title": "Salsa Social", "instructor": "Lena", "studio": "Room A", "date": "2026-12-20", "start_hour": 18, "duration_hours": 2, "capacity": 20, "price": 15, "style": "salsa"}).get_json())
print("class:", client.post("/classes", json={"title": "Ballet Barre", "instructor": "Noor", "studio": "Room B", "date": "2026-12-20", "start_hour": 18, "duration_hours": 1, "capacity": 12, "price": 12, "style": "ballet"}).get_json())
print("booking:", client.post("/bookings", json={"class_id": 1, "customer": "Usman", "seats": 2}).get_json())
print("booking:", client.post("/bookings", json={"class_id": 2, "customer": "Ali", "seats": 3}).get_json())
odd = client.post("/bookings", json={"class_id": 1, "customer": "Sara", "seats": 3})
print("odd partner seats status:", odd.status_code, odd.get_json())
print("class after:", client.get("/classes/1").get_json())
print("revenue:", client.get("/revenue").get_json())
