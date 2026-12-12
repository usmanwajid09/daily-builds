"""Demo: price list, drop off garments, clean, collect, check overdue.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dry_cleaners_api.dry_cleaners_api import create_app


def main():
    client = create_app().test_client()
    print(f"Prices: {client.get('/prices').get_json()}")
    order = client.post("/orders", json={
        "customer_name": "Usman Wajid", "drop_off_date": "2026-12-12",
        "due_date": "2026-12-14",
        "garments": [{"type": "suit", "quantity": 1}, {"type": "shirt", "quantity": 3}]}).get_json()
    print(f"Order {order['id']}: {order['garment_count']} garments, total {order['total']} "
          f"(status {order['status']}, due {order['due_date']})")
    late = client.post("/orders", json={
        "customer_name": "Hamza", "drop_off_date": "2026-12-08", "due_date": "2026-12-10",
        "garments": [{"type": "coat", "quantity": 1}]}).get_json()
    overdue = client.get("/orders/overdue?today=2026-12-12").get_json()
    print(f"Overdue on 2026-12-12: order ids {[o['id'] for o in overdue]}")
    for _ in range(3):
        order = client.post(f"/orders/{order['id']}/advance").get_json()
    print(f"Order {order['id']} after advancing: {order['status']}")
    print(f"Revenue: {client.get('/revenue').get_json()} (late order {late['id']} uncollected)")


if __name__ == "__main__":
    main()
