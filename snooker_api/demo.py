"""Demo: add tables, book, record frames, show a clash, print revenue."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from snooker_api.snooker_api import create_app


def main():
    client = create_app().test_client()
    print("table:", client.post("/tables", json={
        "name": "Table 1", "price_per_hour": 12}).get_json())
    print("table:", client.post("/tables", json={
        "name": "Table 2", "price_per_hour": 10}).get_json())
    print("booking:", client.post("/bookings", json={
        "table_id": 1, "players": ["Usman", "Hamza"], "date": "2026-12-22",
        "start_hour": 19, "duration_hours": 3, "cue_rentals": 2}).get_json())
    print("booking:", client.post("/bookings", json={
        "table_id": 2, "players": ["Ali", "Sara"], "date": "2026-12-22",
        "start_hour": 19, "duration_hours": 2, "cue_rentals": 1}).get_json())
    print("frame:", client.post("/bookings/1/frames", json={
        "scores": {"Usman": 85, "Hamza": 40},
        "breaks": [{"player": "Usman", "points": 62}]}).get_json())
    print("frame:", client.post("/bookings/1/frames", json={
        "scores": {"Usman": 30, "Hamza": 147},
        "breaks": [{"player": "Hamza", "points": 147}]}).get_json())
    clash = client.post("/bookings", json={
        "table_id": 1, "players": ["Late", "Comers"], "date": "2026-12-22",
        "start_hour": 20, "duration_hours": 1})
    print("table clash status:", clash.status_code, clash.get_json())
    print("revenue:", client.get("/revenue").get_json())


if __name__ == "__main__":
    main()
