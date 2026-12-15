import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from arcade_api.arcade_api import create_app

client = create_app().test_client()
print("machine:", client.post("/machines", json={"name": "Pac-Man", "genre": "maze", "token_cost": 2}).get_json())
client.post("/machines", json={"name": "Racer X", "genre": "racing", "token_cost": 3})
print("player:", client.post("/players", json={"name": "Usman"}).get_json())
client.post("/players", json={"name": "Ali"})
print("tokens:", client.post("/token-purchases", json={"player_id": 1, "tokens": 20}).get_json())
client.post("/token-purchases", json={"player_id": 2, "tokens": 10})
print("play:", client.post("/play-sessions", json={"player_id": 1, "machine_id": 1, "score": 12500}).get_json())
client.post("/play-sessions", json={"player_id": 2, "machine_id": 1, "score": 9800})
print("leaderboard:", client.get("/leaderboard").get_json())
print("revenue:", client.get("/revenue").get_json())
