"""Demo: create a train, book seats, double-book (rejected), cancel, re-book.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train_booking_api.app import create_app


def main():
    client = create_app().test_client()

    train = client.post(
        "/trains",
        json={
            "name": "Green Line Express",
            "origin": "Lahore",
            "destination": "Karachi",
            "date": "2026-12-20",
            "fare_per_seat": 2500,
            "total_seats": 5,
        },
    ).get_json()
    print(f"Created train: {train}")

    seats = client.get(f"/trains/{train['id']}/seats").get_json()
    print(f"Seat map: {len(seats)} seats, "
          f"{sum(1 for s in seats if s['status'] == 'free')} free")

    booking = client.post(
        "/bookings",
        json={
            "train_id": train["id"],
            "passenger_name": "Usman Wajid",
            "seat_number": 3,
        },
    ).get_json()
    print(f"Booked seat 3: {booking} (fare charged: {booking['fare']})")

    clash = client.post(
        "/bookings",
        json={
            "train_id": train["id"],
            "passenger_name": "Hamza",
            "seat_number": 3,
        },
    )
    print(f"Double-booking seat 3 -> {clash.status_code}: {clash.get_json()}")

    booking2 = client.post(
        "/bookings",
        json={
            "train_id": train["id"],
            "passenger_name": "Hamza",
            "seat_number": 4,
        },
    ).get_json()
    print(f"Booked seat 4: {booking2} (fare charged: {booking2['fare']})")
    print(f"Total fare charged for 2 bookings: "
          f"{booking['fare'] + booking2['fare']}")

    cancelled = client.post(f"/bookings/{booking['id']}/cancel").get_json()
    print(f"Cancelled booking {booking['id']}: {cancelled}")

    rebooked = client.post(
        "/bookings",
        json={
            "train_id": train["id"],
            "passenger_name": "Hamza",
            "seat_number": 3,
        },
    ).get_json()
    print(f"Re-booked seat 3 after cancel: {rebooked}")

    seats = client.get(f"/trains/{train['id']}/seats").get_json()
    free = sum(1 for s in seats if s["status"] == "free")
    print(f"Final seat map: {len(seats)} seats, {free} free, "
          f"{len(seats) - free} booked")


if __name__ == "__main__":
    main()
