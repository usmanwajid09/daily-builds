"""Demo: book kiln shelves, clash on firing type, fire, check revenue.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pottery_kiln_api.pottery_kiln_api import create_app


def main():
    client = create_app().test_client()
    print(f"Prices: {client.get('/prices').get_json()}")
    booking = client.post("/firings", json={
        "customer_name": "Usman Wajid", "firing_type": "glaze",
        "date": "2026-12-28", "shelves": 3, "pieces": 20}).get_json()
    print(f"Firing {booking['id']}: {booking['firing_type']}, {booking['shelves']} shelves, "
          f"{booking['pieces']} pieces, price {booking['price']}")
    clash = client.post("/firings", json={
        "customer_name": "Hamza", "firing_type": "bisque",
        "date": "2026-12-28", "shelves": 1})
    print(f"Different firing same day -> {clash.status_code}: {clash.get_json()}")
    print("Schedule:", client.get("/schedule/2026-12-28").get_json())
    done = client.post(f"/firings/{booking['id']}/complete").get_json()
    print(f"Firing {done['id']} {done['status']}")
    print(f"Revenue: {client.get('/revenue').get_json()}")


if __name__ == "__main__":
    main()
