import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from axe_throwing_api.axe_throwing_api import create_app

client = create_app().test_client()
for n in (1, 2):
    print("lane:", client.post("/lanes", json={"number": n}).get_json())
b = client.post("/bookings", json={"lane_id": 1, "customer": "Usman",
                                   "date": "2026-12-20", "start_hour": 19,
                                   "hours": 1, "players": 3})
print("booking:", b.get_json())
clash = client.post("/bookings", json={"lane_id": 1, "customer": "Ali",
                                       "date": "2026-12-20", "start_hour": 19,
                                       "players": 2})
print("clashing booking status:", clash.status_code, clash.get_json())
for player, scores in [("Usman", [6, 5, 8, 4, 6]), ("Ali", [3, 6, 2, 5, 1]),
                       ("Sara", [6, 6, 6, 5, 4])]:
    for s in scores:
        client.post("/bookings/1/throws", json={"player": player, "score": s})
print("scoreboard:", client.get("/bookings/1/scoreboard").get_json())
print("leaderboard:", client.get("/leaderboard").get_json())
print("revenue:", client.get("/revenue").get_json())
