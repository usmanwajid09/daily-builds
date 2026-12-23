"""Demo: register players, record matches, print the leaderboard."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from darts_league_api.darts_league_api import create_app


def main():
    client = create_app().test_client()
    for name, nick in [("Usman", "The Finisher"), ("Hamza", "Bullseye"),
                       ("Ali", None), ("Sara", "Sharp")]:
        print("player:", client.post("/players", json={
            "name": name, "nickname": nick}).get_json())
    results = [
        {"player_a": 1, "player_b": 2, "date": "2026-12-22", "legs_a": 5,
         "legs_b": 3, "one_eighties_a": 2, "one_eighties_b": 1,
         "checkout_a": 121, "checkout_b": 64},
        {"player_a": 3, "player_b": 4, "date": "2026-12-22", "legs_a": 2,
         "legs_b": 5, "one_eighties_b": 3, "checkout_b": 170},
        {"player_a": 1, "player_b": 4, "date": "2026-12-23", "legs_a": 5,
         "legs_b": 4, "one_eighties_a": 1, "checkout_a": 98},
        {"player_a": 2, "player_b": 3, "date": "2026-12-23", "legs_a": 5,
         "legs_b": 1, "one_eighties_a": 1, "checkout_a": 76},
    ]
    for r in results:
        print("match:", client.post("/matches", json=r).get_json())
    dup = client.post("/matches", json=results[0])
    print("duplicate match status:", dup.status_code, dup.get_json())
    print("leaderboard:")
    for row in client.get("/leaderboard").get_json()["leaderboard"]:
        print(f"  {row['position']}. {row['name']}: {row['points']} pts, "
              f"W{row['wins']}-L{row['losses']}, leg diff {row['leg_diff']:+d}, "
              f"180s {row['one_eighties']}, best checkout {row['best_checkout']}")
    print("summary:", client.get("/summary").get_json())


if __name__ == "__main__":
    main()
