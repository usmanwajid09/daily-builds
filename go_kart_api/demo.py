import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from go_kart_api.go_kart_api import create_app

client = create_app().test_client()
for n in (1, 2):
    print("kart:", client.post("/karts", json={"number": n}).get_json())
s = client.post("/sessions", json={"kart_id": 1, "driver": "Usman",
                                   "date": "2026-12-20", "start_hour": 18, "hours": 1})
print("session:", s.get_json())
clash = client.post("/sessions", json={"kart_id": 1, "driver": "Ali",
                                       "date": "2026-12-20", "start_hour": 18})
print("clashing session status:", clash.status_code, clash.get_json())
for t in (42.5, 41.2, 43.0):
    client.post("/sessions/1/laps", json={"lap_time_seconds": t})
client.post("/sessions", json={"kart_id": 2, "driver": "Sara",
                               "date": "2026-12-20", "start_hour": 18})
client.post("/sessions/2/laps", json={"lap_time_seconds": 40.8})
print("leaderboard:", client.get("/leaderboard").get_json())
print("revenue:", client.get("/revenue").get_json())
