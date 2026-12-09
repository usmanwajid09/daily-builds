"""Demo: record donations, distribute a parcel, check low stock/expiry.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from food_bank_api.app import create_app


def main():
    client = create_app().test_client()
    client.post("/donations", json={"item": "rice", "quantity": 50,
                                    "expiry_date": "2027-06-01", "donor": "Bakery Co"})
    client.post("/donations", json={"item": "milk", "quantity": 8,
                                    "expiry_date": "2026-12-12"})
    print(f"Inventory: {client.get('/inventory').get_json()}")
    parcel = client.post("/parcels", json={
        "recipient": "Family A", "date": "2026-12-09",
        "items": [{"item": "rice", "quantity": 5}, {"item": "milk", "quantity": 2}]}).get_json()
    print(f"Parcel {parcel['id']} for {parcel['recipient']}: {parcel['items']}")
    print(f"Low stock (<=10): {client.get('/low-stock?threshold=10').get_json()}")
    print(f"Expiring within 7 days of 2026-12-09: "
          f"{client.get('/expiring-soon?as_of=2026-12-09&days=7').get_json()}")


if __name__ == "__main__":
    main()
