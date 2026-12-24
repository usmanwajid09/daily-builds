"""Demo: open a ramp, run a session, book skaters and helmets."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from skate_park_api.skate_park_api import create_app


def main():
    client = create_app().test_client()
    ramp = client.post("/ramps", json={
        "name": "Main Half-Pipe", "difficulty": "advanced",
        "capacity": 20}).get_json()
    session = client.post("/sessions", json={
        "ramp_id": ramp["id"], "date": "2026-12-27", "start_time": "16:00",
        "duration_hours": 2, "capacity": 12, "price_per_skater": 8.0,
        "helmet_stock": 6, "helmet_price": 2.5}).get_json()
    print(f"session #{session['id']} on {ramp['name']}: "
          f"{session['spots_left']} spots, {session['helmets_left']} "
          f"helmets, {session['price_per_skater']:.2f}/skater")

    booking = client.post("/bookings", json={
        "session_id": session["id"], "customer": "Usman",
        "skaters": 4, "helmets": 3}).get_json()
    print(f"booking #{booking['id']} for {booking['customer']}: "
          f"{booking['skaters']} skaters + {booking['helmets']} helmets "
          f"= {booking['total']:.2f}")

    full = client.post("/bookings", json={
        "session_id": session["id"], "customer": "Big Crew",
        "skaters": 9, "helmets": 0})
    print(f"over-capacity booking -> {full.status_code}: "
          f"{full.get_json()['error']}")
    no_helmets = client.post("/bookings", json={
        "session_id": session["id"], "customer": "Careful Crew",
        "skaters": 4, "helmets": 4})
    print(f"helmet shortage -> {no_helmets.status_code}: "
          f"{no_helmets.get_json()['error']}")

    client.post(f"/bookings/{booking['id']}/cancel")
    view = client.get(f"/sessions/{session['id']}").get_json()
    print(f"after cancelling booking #{booking['id']}: "
          f"{view['spots_left']} spots and {view['helmets_left']} "
          "helmets back")
    client.post("/bookings", json={
        "session_id": session["id"], "customer": "Ayesha",
        "skaters": 6, "helmets": 6})
    print("revenue:", client.get("/revenue").get_json())


if __name__ == "__main__":
    main()
