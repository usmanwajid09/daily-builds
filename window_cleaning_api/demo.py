"""Demo: price a recurring booking, clash, complete, auto-rebook.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from window_cleaning_api.window_cleaning_api import create_app


def main():
    client = create_app().test_client()
    print(f"Prices: {client.get('/prices').get_json()}")
    booking = client.post("/bookings", json={
        "customer_name": "Usman Wajid", "address": "12 Main Boulevard, Lahore",
        "property_size": "medium", "date": "2026-12-16", "time": "09:00",
        "windows": 16, "recurring": True}).get_json()
    print(f"Booking {booking['id']}: {booking['property_size']}, {booking['windows']} windows, "
          f"recurring={booking['recurring']}, price {booking['price']}")
    clash = client.post("/bookings", json={
        "customer_name": "Hamza", "address": "4 Canal Road", "property_size": "small",
        "date": "2026-12-16", "time": "09:00"})
    print(f"Same slot again -> {clash.status_code}: {clash.get_json()}")
    done = client.post(f"/bookings/{booking['id']}/complete").get_json()
    print(f"Booking {done['id']} {done['status']}; next recurring visit "
          f"#{done['next_booking_id']} on {done['next_date']}")
    print(f"Revenue: {client.get('/revenue').get_json()}")


if __name__ == "__main__":
    main()
