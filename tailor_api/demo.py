"""Demo: save measurements, order stitching, advance, check overdue.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tailor_api.app import create_app


def main():
    client = create_app().test_client()
    customer = client.post("/customers", json={
        "name": "Usman Wajid",
        "measurements": {"chest": 40, "waist": 34, "sleeve": 25}}).get_json()
    print(f"Customer {customer['id']}: {customer['name']} {customer['measurements']}")
    order = client.post("/orders", json={
        "customer_id": customer["id"], "garment_type": "shalwar_kameez",
        "quantity": 2, "due_date": "2026-12-20"}).get_json()
    print(f"Order {order['id']}: 2x shalwar_kameez total {order['total_price']} "
          f"due {order['due_date']} ({order['status']})")
    for _ in range(3):
        order = client.post(f"/orders/{order['id']}/advance").get_json()
    print(f"Order {order['id']} after advancing: {order['status']}")
    late = client.post("/orders", json={
        "customer_id": customer["id"], "garment_type": "shirt",
        "due_date": "2026-12-10"}).get_json()
    overdue = client.get("/orders/overdue?as_of=2026-12-15").get_json()
    print(f"Overdue as of 2026-12-15: {[o['id'] for o in overdue]} (shirt order {late['id']})")


if __name__ == "__main__":
    main()
