import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from music_school_api.music_school_api import create_app

client = create_app().test_client()
print("lesson:", client.post("/lessons", json={"title": "Piano Foundations", "teacher": "Sara", "room": "Room A", "instrument": "piano", "date": "2026-12-20", "start_hour": 10, "duration_hours": 2, "capacity": 6, "price": 40}).get_json())
print("lesson:", client.post("/lessons", json={"title": "Guitar Basics", "teacher": "Omar", "room": "Room B", "instrument": "guitar", "date": "2026-12-20", "start_hour": 10, "duration_hours": 1, "capacity": 8, "price": 35}).get_json())
print("enrolment:", client.post("/enrolments", json={"lesson_id": 1, "student": "Usman", "age": 21}).get_json())
print("enrolment:", client.post("/enrolments", json={"lesson_id": 1, "student": "Ali", "age": 19}).get_json())
print("enrolment:", client.post("/enrolments", json={"lesson_id": 2, "student": "Usman", "brings_instrument": True}).get_json())
clash = client.post("/lessons", json={"title": "Violin Intro", "teacher": "Sara", "room": "Room C", "instrument": "violin", "date": "2026-12-20", "start_hour": 11, "capacity": 5, "price": 45})
print("teacher clash status:", clash.status_code, clash.get_json())
print("lesson after:", client.get("/lessons/1").get_json())
print("revenue:", client.get("/revenue").get_json())
