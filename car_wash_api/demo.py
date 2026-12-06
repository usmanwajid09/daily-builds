"""Demo: create packages, book washes, clash on one slot, complete, revenue.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from car_wash_api.app import create_app


def main():
    client = create_app().test_client()

    basic = client.post(
        "/packages",
        json={"name": "Basic Wash", "price": 800, "duration_minutes": 30},
    ).get_json()
    print(f"Created package: {basic}")

    premium = client.post(
        "/packages",
        json={"name": "Premium Wash", "price": 2000, "duration_minutes": 60},
    ).get_json()
    print(f"Created package: {premium}")

    booking1 = client.post(
        "/bookings",
        json={
            "customer_name": "Usman Wajid",
            "car_plate": "LHR-123",
            "package_id": premium["id"],
            "date": "2026-12-20",
            "start_time": "10:00",
        },
    ).get_json()
    print(f"Booked Premium Wash 2026-12-20 10:00: {booking1}")

    clash = client.post(
        "/bookings",
        json={
            "customer_name": "Hamza",
            "car_plate": "LHR-456",
            "package_id": basic["id"],
            "date": "2026-12-20",
            "start_time": "10:00",
        },
    )
    print(f"Second booking at 10:00 -> {clash.status_code}: {clash.get_json()}")

    booking2 = client.post(
        "/bookings",
        json={
            "customer_name": "Hamza",
            "car_plate": "LHR-456",
            "package_id": basic["id"],
            "date": "2026-12-20",
            "start_time": "11:00",
        },
    ).get_json()
    print(f"Booked Basic Wash 2026-12-20 11:00: {booking2}")

    completed = client.post(f"/bookings/{booking1['id']}/complete").get_json()
    print(f"Completed booking {booking1['id']}: {completed}")

    revenue = client.get("/revenue").get_json()
    print(
        f"Revenue: {revenue['completed_bookings']} completed booking(s), "
        f"total revenue {revenue['total_revenue']}"
    )

    cancelled = client.post(f"/bookings/{booking2['id']}/cancel").get_json()
    print(f"Cancelled booking {booking2['id']}: {cancelled}")

    revenue = client.get("/revenue").get_json()
    print(
        f"Final revenue: {revenue['completed_bookings']} completed booking(s), "
        f"total revenue {revenue['total_revenue']}"
    )


if __name__ == "__main__":
    main()
