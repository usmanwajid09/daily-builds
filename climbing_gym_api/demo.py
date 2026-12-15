import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from climbing_gym_api.climbing_gym_api import create_app

client = create_app().test_client()
for name, grade in [("Warm-Up Slab", "V1"), ("Crimpy Corner", "V3"), ("Dyno Dan", "V5"), ("Pocket Rocket", "V4")]:
    print("route:", client.post("/routes", json={"name": name, "grade": grade}).get_json())
client.post("/climbers", json={"name": "Usman"})
client.post("/climbers", json={"name": "Ali"})
print("checkin:", client.post("/climbers/1/checkin").get_json())
client.post("/climbers/2/checkin")
for route_id, attempts in [(1, 1), (2, 3), (4, 2)]:
    print("send:", client.post("/sends", json={"climber_id": 1, "route_id": route_id, "attempts": attempts}).get_json())
client.post("/sends", json={"climber_id": 2, "route_id": 3, "attempts": 6})
print("summary:", client.get("/climbers/1/summary").get_json())
print("leaderboard:", client.get("/leaderboard").get_json())
