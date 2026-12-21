"""Demo: sessions, skate rentals, a private-ice clash, revenue."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ice_rink_api.ice_rink_api import create_app


def main():
    client = create_app().test_client()
    print("skates:", client.post("/skates", json={"size": 42, "quantity": 10}).get_json())
    print("session:", client.post("/sessions", json={
        "title": "Public Skate", "date": "2026-12-21", "start_hour": 14,
        "duration_hours": 2, "capacity": 80, "price": 12}).get_json())
    print("booking:", client.post("/bookings", json={
        "session_id": 1, "skater": "Usman", "spots": 2,
        "skate_rentals": 2, "skate_size": 42}).get_json())
    print("booking:", client.post("/bookings", json={
        "session_id": 1, "skater": "Ali", "spots": 1}).get_json())
    print("private:", client.post("/private-bookings", json={
        "name": "Hockey Club", "date": "2026-12-21", "start_hour": 18,
        "duration_hours": 2, "price_per_hour": 150, "guests": 20}).get_json())
    clash = client.post("/private-bookings", json={
        "name": "Late Party", "date": "2026-12-21", "start_hour": 15,
        "duration_hours": 1, "price_per_hour": 150})
    print("private clash status:", clash.status_code, clash.get_json())
    print("revenue:", client.get("/revenue").get_json())


if __name__ == "__main__":
    main()
