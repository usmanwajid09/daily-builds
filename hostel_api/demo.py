"""Demo: add a dorm room, book a bed, double-book (rejected), occupancy.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hostel_api.app import create_app


def main():
    client = create_app().test_client()
    room = client.post("/rooms", json={
        "room_number": "Dorm A", "beds": 6, "price_per_night": 1500}).get_json()
    print(f"Room {room['id']}: {room['room_number']} with {room['bed_count']} beds "
          f"at {room['price_per_night']}/night")
    booking = client.post("/bookings", json={
        "guest_name": "Usman Wajid", "room_id": room["id"], "bed_number": 1,
        "check_in": "2026-12-20", "check_out": "2026-12-23"}).get_json()
    print(f"Booking {booking['id']}: bed {booking['bed_number']}, {booking['nights']} nights, "
          f"total {booking['total_price']} ({booking['status']})")
    clash = client.post("/bookings", json={
        "guest_name": "Hamza", "room_id": room["id"], "bed_number": 1,
        "check_in": "2026-12-22", "check_out": "2026-12-25"})
    print(f"Overlapping bed 1 booking -> {clash.status_code}: {clash.get_json()}")
    checked = client.post(f"/bookings/{booking['id']}/check-in").get_json()
    print(f"Booking {checked['id']}: {checked['status']}")
    occupancy = client.get("/occupancy?date=2026-12-21").get_json()
    print(f"Occupancy 2026-12-21: {occupancy['occupied_beds']}/{occupancy['total_beds']} "
          f"beds ({occupancy['occupancy_percent']}%)")


if __name__ == "__main__":
    main()
