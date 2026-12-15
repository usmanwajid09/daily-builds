import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mini_golf_api.mini_golf_api import create_app

client = create_app().test_client()
print("course:", client.post("/courses", json={"name": "Pirate Cove", "pars": [2, 3, 2, 3, 4, 2, 3, 2, 3]}).get_json())
for player, scores in [("Usman", [2, 2, 3, 3, 3, 2, 4, 2, 2]), ("Ali", [3, 3, 2, 4, 4, 3, 3, 3, 3])]:
    rid = client.post("/rounds", json={"course_id": 1, "player": player}).get_json()["id"]
    for hole, strokes in enumerate(scores, start=1):
        view = client.post(f"/rounds/{rid}/scores", json={"hole": hole, "strokes": strokes}).get_json()
    print(player, "total", view["total"], "vs par", view["vs_par"], view["status"])
print("leaderboard:", client.get("/leaderboard?course_id=1").get_json())
