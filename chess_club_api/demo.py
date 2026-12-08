"""Demo: add chess club members, record results, show the leaderboard.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chess_club_api.app import create_app


def main():
    client = create_app().test_client()
    usman = client.post("/members", json={"name": "Usman"}).get_json()
    hamza = client.post("/members", json={"name": "Hamza", "rating": 1400}).get_json()
    print(f"Members: {usman['name']} {usman['rating']}, {hamza['name']} {hamza['rating']}")
    match = client.post("/matches", json={"white_id": usman["id"], "black_id": hamza["id"],
                                          "result": "white"}).get_json()
    print(f"Usman (White) beat Hamza: {match['white_rating_before']} -> {match['white_rating_after']}, "
          f"Hamza {match['black_rating_before']} -> {match['black_rating_after']}")
    client.post("/matches", json={"white_id": hamza["id"], "black_id": usman["id"], "result": "draw"})
    board = client.get("/leaderboard").get_json()
    print(f"Leaderboard: {[(m['rank'], m['name'], m['rating']) for m in board]}")


if __name__ == "__main__":
    main()
