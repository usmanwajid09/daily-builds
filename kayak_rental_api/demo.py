"""Demo: guided tandem hire, seat check, fleet limit, return, revenue.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kayak_rental_api.kayak_rental_api import create_app


def main():
    client = create_app().test_client()
    print(f"Rates: {client.get('/rates').get_json()}")
    rental = client.post("/rentals", json={
        "customer_name": "Usman Wajid", "kayak_type": "tandem",
        "date": "2026-12-27", "time": "08:00", "hours": 3, "quantity": 2,
        "participants": 4, "guided": True}).get_json()
    print(f"Rental {rental['id']}: {rental['quantity']}x tandem, {rental['participants']} "
          f"people, guided={rental['guided']}, price {rental['price']}")
    too_many = client.post("/rentals", json={
        "customer_name": "Hamza", "kayak_type": "single", "date": "2026-12-27",
        "time": "08:00", "participants": 2})
    print(f"2 people in a single -> {too_many.status_code}: {too_many.get_json()}")
    clash = client.post("/rentals", json={
        "customer_name": "Hamza", "kayak_type": "tandem", "date": "2026-12-27",
        "time": "08:00", "quantity": 4})
    print(f"Over fleet limit -> {clash.status_code}: {clash.get_json()}")
    done = client.post(f"/rentals/{rental['id']}/complete").get_json()
    print(f"Rental {done['id']} {done['status']}")
    print(f"Revenue: {client.get('/revenue').get_json()}")


if __name__ == "__main__":
    main()
