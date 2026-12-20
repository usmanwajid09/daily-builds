import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from photography_studio_api.photography_studio_api import create_app

client = create_app().test_client()
print("session:", client.post("/sessions", json={"client": "Usman", "photographer": "Ayesha", "shoot_type": "wedding", "location": "outdoor", "date": "2026-12-20", "start_hour": 10, "duration_hours": 4, "price": 800}).get_json())
print("session:", client.post("/sessions", json={"client": "Ali", "photographer": "Ayesha", "shoot_type": "portrait", "location": "studio", "date": "2026-12-20", "start_hour": 16, "duration_hours": 1, "price": 250}).get_json())
clash = client.post("/sessions", json={"client": "Sara", "photographer": "Ayesha", "shoot_type": "family", "location": "outdoor", "date": "2026-12-20", "start_hour": 12, "duration_hours": 1, "price": 300})
print("photographer clash status:", clash.status_code, clash.get_json())
print("sessions:", client.get("/sessions?photographer=ayesha").get_json())
print("revenue:", client.get("/revenue").get_json())
