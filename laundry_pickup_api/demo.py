"""Demo: price a laundry order and walk it through the status flow.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from laundry_pickup_api.app import create_app


def main():
    client = create_app().test_client()
    print(f"Pricing per kg: {client.get('/pricing').get_json()['rates_per_kg']}")
    order = client.post("/orders", json={"customer_name": "Usman Wajid", "items": 12,
                                         "weight_kg": 4.5, "service": "wash_iron"}).get_json()
    print(f"Order {order['id']}: {order['items']} items, {order['weight_kg']}kg, "
          f"total {order['total']} PKR ({order['status']})")
    for _ in range(3):
        order = client.post(f"/orders/{order['id']}/advance").get_json()
    print(f"Order {order['id']} after advancing: {order['status']}")
    bad = client.post("/orders", json={"customer_name": "Hamza", "items": 0, "weight_kg": 2})
    print(f"Zero items -> {bad.status_code}: {bad.get_json()}")
    print(f"Delivered orders: {[o['id'] for o in client.get('/orders?status=delivered').get_json()]}")


if __name__ == "__main__":
    main()
