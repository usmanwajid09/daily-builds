"""Demo: add coworking spaces, book a room, show overlap/cancel handling.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from coworking_api.app import create_app


def main():
    client = create_app().test_client()
    room = client.post("/spaces", json={"name": "Room A", "kind": "room", "capacity": 6}).get_json()
    client.post("/spaces", json={"name": "Desk 1", "kind": "desk"})
    booking = client.post("/bookings", json={
        "space_id": room["id"], "member_name": "Usman", "date": "2026-12-10",
        "start_time": "09:00", "end_time": "11:00", "attendees": 4}).get_json()
    print(f"Booked {room['name']} {booking['date']} "
          f"{booking['start_time']}-{booking['end_time']} for {booking['attendees']}")
    clash = client.post("/bookings", json={
        "space_id": room["id"], "member_name": "Hamza", "date": "2026-12-10",
        "start_time": "10:00", "end_time": "12:00"})
    print(f"Overlapping booking rejected: {clash.status_code} {clash.get_json()['error']}")
    client.post(f"/bookings/{booking['id']}/cancel")
    rebooked = client.post("/bookings", json={
        "space_id": room["id"], "member_name": "Hamza", "date": "2026-12-10",
        "start_time": "10:00", "end_time": "12:00"})
    print(f"After cancel, rebooking status: {rebooked.status_code}")
    availability = client.get(
        f"/spaces/{room['id']}/availability?date=2026-12-10").get_json()
    print(f"Availability: {availability}")


if __name__ == "__main__":
    main()
