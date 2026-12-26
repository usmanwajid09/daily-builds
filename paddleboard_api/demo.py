"""Demo: book boards, hit the fleet limit, complete, check revenue.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from paddleboard_api.paddleboard_api import create_app


def main():
    client = create_app().test_client()
    print(f"Rates: {client.get('/rates').get_json()}")
    rental = client.post("/rentals", json={
        "customer_name": "Usman Wajid", "board_type": "inflatable",
        "date": "2026-12-27", "time": "09:00", "hours": 2, "quantity": 3}).get_json()
    print(f"Rental {rental['id']}: {rental['quantity']}x {rental['board_type']} "
          f"for {rental['hours']}h, price {rental['price']}, deposit {rental['deposit']}")
    clash = client.post("/rentals", json={
        "customer_name": "Hamza", "board_type": "inflatable",
        "date": "2026-12-27", "time": "09:00", "hours": 1, "quantity": 4})
    print(f"Over fleet limit -> {clash.status_code}: {clash.get_json()}")
    print("Availability:", client.get(
        "/availability?board_type=inflatable&date=2026-12-27&time=09:00").get_json())
    done = client.post(f"/rentals/{rental['id']}/complete").get_json()
    print(f"Rental {done['id']} {done['status']}")
    print(f"Revenue: {client.get('/revenue').get_json()}")


if __name__ == "__main__":
    main()
