"""Demo: stock bouquets, open a delivery slot, order, oversell, deliver.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from florist_api.florist_api import create_app


def main():
    client = create_app().test_client()
    roses = client.post("/bouquets", json={"name": "Red Roses", "price": 3500, "stock": 5}).get_json()
    slot = client.post("/delivery-slots",
                       json={"date": "2026-12-14", "time": "10:00", "capacity": 2}).get_json()
    print(f"Bouquet: {roses['name']} x{roses['stock']}; slot {slot['date']} {slot['time']} "
          f"({slot['places_left']} places)")
    order = client.post("/orders", json={"customer_name": "Usman Wajid", "bouquet_id": roses["id"],
                                         "quantity": 2, "delivery_slot_id": slot["id"]}).get_json()
    print(f"Order {order['id']} total: {order['total']} (status {order['status']})")
    too_many = client.post("/orders", json={"customer_name": "Hamza", "bouquet_id": roses["id"],
                                            "quantity": 99})
    print(f"Overselling roses -> {too_many.status_code}: {too_many.get_json()}")
    for _ in range(3):
        order = client.post(f"/orders/{order['id']}/advance").get_json()
    print(f"Order {order['id']} after advancing: {order['status']}")
    print(f"Revenue: {client.get('/revenue').get_json()}")


if __name__ == "__main__":
    main()
