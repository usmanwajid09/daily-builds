import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cooking_class_api.cooking_class_api import create_app

client = create_app().test_client()
print("class:", client.post("/classes", json={"title": "Handmade Pasta", "chef": "Giulia", "cuisine": "Italian", "date": "2026-12-20", "start_hour": 11, "duration_hours": 3, "stations": 10, "price": 70, "ingredient_cost_per_seat": 18}).get_json())
print("class:", client.post("/classes", json={"title": "Sushi Basics", "chef": "Kenji", "cuisine": "Japanese", "date": "2026-12-20", "start_hour": 17, "duration_hours": 2, "stations": 8, "price": 85, "ingredient_cost_per_seat": 30}).get_json())
print("booking:", client.post("/bookings", json={"class_id": 1, "customer": "Usman", "seats": 2, "dietary": "vegetarian"}).get_json())
print("booking:", client.post("/bookings", json={"class_id": 2, "customer": "Ali", "seats": 1}).get_json())
clash = client.post("/classes", json={"title": "Clash", "chef": "Omar", "cuisine": "Thai", "date": "2026-12-20", "start_hour": 12, "duration_hours": 2, "stations": 6, "price": 50})
print("kitchen clash status:", clash.status_code, clash.get_json())
print("class after:", client.get("/classes/1").get_json())
print("revenue:", client.get("/revenue").get_json())
