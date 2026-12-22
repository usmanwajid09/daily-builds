"""Demo: add cages, book sessions, show a clash, print revenue."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from batting_cage_api.batting_cage_api import create_app


def main():
    client = create_app().test_client()
    print("cage:", client.post("/cages", json={
        "name": "Pro Cage", "price_per_hour": 30,
        "pitch_speeds": [60, 70, 80, 90]}).get_json())
    print("cage:", client.post("/cages", json={
        "name": "Rookie Cage", "price_per_hour": 20,
        "pitch_speeds": [40, 50, 60]}).get_json())
    print("booking:", client.post("/bookings", json={
        "cage_id": 1, "customer": "Usman", "date": "2026-12-22",
        "start_hour": 18, "duration_hours": 2, "pitch_speed": 80,
        "tokens": 10, "helmet_rentals": 2}).get_json())
    print("booking:", client.post("/bookings", json={
        "cage_id": 2, "customer": "Hamza", "date": "2026-12-22",
        "start_hour": 18, "duration_hours": 1, "pitch_speed": 50,
        "tokens": 5, "helmet_rentals": 1}).get_json())
    clash = client.post("/bookings", json={
        "cage_id": 1, "customer": "Late", "date": "2026-12-22",
        "start_hour": 19, "duration_hours": 1, "pitch_speed": 70})
    print("cage clash status:", clash.status_code, clash.get_json())
    print("revenue:", client.get("/revenue").get_json())


if __name__ == "__main__":
    main()
