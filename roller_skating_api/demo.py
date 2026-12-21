"""Demo: a session, bookings, a party, an over-capacity clash, revenue."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from roller_skating_api.roller_skating_api import create_app


def main():
    client = create_app().test_client()
    print("skates:", client.post("/skates", json={"size": 40, "quantity": 20}).get_json())
    print("session:", client.post("/sessions", json={
        "title": "Disco Skate", "date": "2026-12-21", "start_hour": 17,
        "duration_hours": 3, "capacity": 60, "price": 10,
        "party_price_per_guest": 15}).get_json())
    print("booking:", client.post("/bookings", json={
        "session_id": 1, "skater": "Usman", "spots": 2,
        "skate_rentals": 2, "skate_size": 40}).get_json())
    print("party:", client.post("/parties", json={
        "session_id": 1, "host": "Ayesha", "guests": 12,
        "skate_rentals": 12, "skate_size": 40}).get_json())
    clash = client.post("/parties", json={
        "session_id": 1, "host": "Too Big", "guests": 50})
    print("party over-capacity status:", clash.status_code, clash.get_json())
    print("revenue:", client.get("/revenue").get_json())


if __name__ == "__main__":
    main()
