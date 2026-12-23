"""Demo: add fields, book sessions, show over-capacity, print revenue."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from airsoft_api.airsoft_api import create_app


def main():
    client = create_app().test_client()
    print("field:", client.post("/fields", json={
        "name": "Woodland", "capacity": 20, "price_per_player": 25,
        "gun_stock": 12, "mask_stock": 16}).get_json())
    print("field:", client.post("/fields", json={
        "name": "CQB Arena", "capacity": 10, "price_per_player": 20}).get_json())
    print("session:", client.post("/sessions", json={
        "field_id": 1, "players": [f"P{i}" for i in range(1, 11)],
        "date": "2026-12-22", "start_hour": 14, "duration_hours": 3,
        "rental_guns": 6, "rental_masks": 8}).get_json())
    print("session:", client.post("/sessions", json={
        "field_id": 2, "players": [f"Q{i}" for i in range(1, 7)],
        "date": "2026-12-22", "start_hour": 14, "duration_hours": 2,
        "rental_guns": 4, "rental_masks": 6}).get_json())
    over = client.post("/sessions", json={
        "field_id": 1, "players": [f"R{i}" for i in range(1, 13)],
        "date": "2026-12-22", "start_hour": 15, "duration_hours": 2})
    print("over-capacity status:", over.status_code, over.get_json())
    print("revenue:", client.get("/revenue").get_json())


if __name__ == "__main__":
    main()
