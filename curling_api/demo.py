"""Demo: add sheets, book games, show a clash, print revenue."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from curling_api.curling_api import create_app


def game(sheet, a, b, start):
    return {"sheet_id": sheet, "team_a": a, "team_b": b,
            "players_a": [f"{a}{i}" for i in range(1, 5)],
            "players_b": [f"{b}{i}" for i in range(1, 5)],
            "date": "2026-12-21", "start_hour": start, "duration_hours": 2,
            "ends": 8, "stone_rentals": 16, "broom_rentals": 8}


def main():
    client = create_app().test_client()
    print("sheet:", client.post("/sheets", json={
        "name": "Sheet 1", "price_per_hour": 40}).get_json())
    print("sheet:", client.post("/sheets", json={
        "name": "Sheet 2", "price_per_hour": 35}).get_json())
    print("booking:", client.post("/games", json=game(1, "Rocks", "Sweepers", 18)).get_json())
    print("booking:", client.post("/games", json=game(2, "Granite", "Hackers", 18)).get_json())
    clash = client.post("/games", json=game(1, "Late", "Comers", 19))
    print("sheet clash status:", clash.status_code, clash.get_json())
    print("revenue:", client.get("/revenue").get_json())


if __name__ == "__main__":
    main()
