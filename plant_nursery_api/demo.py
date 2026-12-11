"""Demo: stock plants, place an order, hit the oversell guard.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from plant_nursery_api.app import create_app


def main():
    client = create_app().test_client()
    rose = client.post("/plants", json={
        "name": "Rose bush", "price": 12.50, "stock": 8}).get_json()
    fern = client.post("/plants", json={
        "name": "Fern", "price": 6.00, "stock": 3}).get_json()
    print(f"Catalogue: {rose['name']} £{rose['price']:.2f} x{rose['stock']}, "
          f"{fern['name']} £{fern['price']:.2f} x{fern['stock']}")
    order = client.post("/orders", json={"customer": "Mia", "items": [
        {"plant_id": rose["id"], "quantity": 2},
        {"plant_id": fern["id"], "quantity": 1}]}).get_json()
    print(f"Order {order['id']} for {order['customer']}: "
          f"£{order['total']:.2f} ({order['status']})")
    greedy = client.post("/orders", json={"customer": "Noah", "items": [
        {"plant_id": fern["id"], "quantity": 5}]})
    print(f"Oversell attempt: {greedy.status_code} "
          f"({greedy.get_json()['error']})")
    low = client.get("/low-stock").get_json()
    print(f"Low stock: {[(p['name'], p['stock']) for p in low]}")
    print(f"Revenue: {client.get('/revenue').get_json()}")


if __name__ == "__main__":
    main()
