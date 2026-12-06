"""Demo: create a bus route, book seats, double-book (rejected), cancel, re-book.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bus_booking_api.app import create_app


def main():
    client = create_app().test_client()

    route = client.post(
        "/routes",
        json={
            "name": "Daewoo Express",
            "origin": "Lahore",
            "destination": "Islamabad",
            "date": "2026-12-20",
            "departure_time": "08:00",
            "fare_per_seat": 1800,
            "total_seats": 4,
        },
    ).get_json()
    print(f"Created route: {route}")

    seats = client.get(f"/routes/{route['id']}/seats").get_json()
    print(f"Seat map: {len(seats)} seats, "
          f"{sum(1 for s in seats if s['status'] == 'free')} free")

    booking = client.post(
        "/bookings",
        json={
            "route_id": route["id"],
            "passenger_name": "Usman Wajid",
            "seat_number": 2,
        },
    ).get_json()
    print(f"Booked seat 2: {booking} (fare charged: {booking['fare']})")

    clash = client.post(
        "/bookings",
        json={
            "route_id": route["id"],
            "passenger_name": "Hamza",
            "seat_number": 2,
        },
    )
    print(f"Double-booking seat 2 -> {clash.status_code}: {clash.get_json()}")

    booking2 = client.post(
        "/bookings",
        json={
            "route_id": route["id"],
            "passenger_name": "Hamza",
            "seat_number": 3,
        },
    ).get_json()
    print(f"Booked seat 3: {booking2} (fare charged: {booking2['fare']})")
    print(f"Total fare charged for 2 bookings: "
          f"{booking['fare'] + booking2['fare']}")

    cancelled = client.post(f"/bookings/{booking['id']}/cancel").get_json()
    print(f"Cancelled booking {booking['id']}: {cancelled}")

    rebooked = client.post(
        "/bookings",
        json={
            "route_id": route["id"],
            "passenger_name": "Hamza",
            "seat_number": 2,
        },
    ).get_json()
    print(f"Re-booked seat 2 after cancel: {rebooked}")

    seats = client.get(f"/routes/{route['id']}/seats").get_json()
    free = sum(1 for s in seats if s["status"] == "free")
    print(f"Final seat map: {len(seats)} seats, {free} free, "
          f"{len(seats) - free} booked")

    revenue = client.get(f"/routes/{route['id']}/revenue").get_json()
    print(f"Revenue summary: {revenue}")


if __name__ == "__main__":
    main()
