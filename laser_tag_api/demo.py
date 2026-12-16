import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from laser_tag_api.laser_tag_api import create_app

client = create_app().test_client()
print("arena:", client.post("/arenas", json={"name": "Nebula", "capacity": 4}).get_json())
print("game:", client.post("/games", json={"arena_id": 1, "date": "2026-12-20",
                                            "start_hour": 18}).get_json())
for name, team in [("Usman", "red"), ("Ali", "red"), ("Sara", "blue"), ("Omar", "blue")]:
    print("player:", client.post("/games/1/players",
                                 json={"name": name, "team": team}).get_json())
full = client.post("/games/1/players", json={"name": "Extra", "team": "red"})
print("over-capacity status:", full.status_code, full.get_json())
client.post("/games/1/players/1/score", json={"points": 300})
client.post("/games/1/players/3/score", json={"points": 250})
client.post("/games/1/players/2/score", json={"points": 100})
print("scoreboard:", client.get("/games/1/scoreboard").get_json())
print("finish:", client.post("/games/1/finish").get_json()["status"])
print("revenue:", client.get("/revenue").get_json())
