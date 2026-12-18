import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ski_resort_api.ski_resort_api import create_app

client = create_app().test_client()
print("lift:", client.post("/lifts", json={"name": "Summit Gondola", "difficulty": "black", "capacity_per_hour": 2400}).get_json())
print("lift:", client.post("/lifts", json={"name": "Nursery Drag", "difficulty": "green", "status": "closed"}).get_json())
print("pass:", client.post("/passes", json={"holder": "Usman", "category": "adult", "days": 3, "start_date": "2026-12-24"}).get_json())
print("pass:", client.post("/passes", json={"holder": "Ali", "category": "child", "days": 1, "start_date": "2026-12-24"}).get_json())
print("scan:", client.post("/passes/1/scan", json={"lift_id": 1, "date": "2026-12-25"}).get_json())
closed = client.post("/passes/1/scan", json={"lift_id": 2, "date": "2026-12-25"})
print("closed-lift scan status:", closed.status_code, closed.get_json())
expired = client.post("/passes/2/scan", json={"lift_id": 1, "date": "2026-12-26"})
print("expired scan status:", expired.status_code, expired.get_json())
print("revenue:", client.get("/revenue").get_json())
