"""Demo: batch stock, dozen discount, pre-order slot capacity, revenue.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from donut_shop_api import create_app


def main():
    client = create_app().test_client()
    glazed = client.post("/donuts", json={"name": "Glazed", "price": 150,
                                          "stock": 120}).get_json()
    choc = client.post("/donuts", json={"name": "Chocolate Frosted", "price": 180,
                                        "stock": 60}).get_json()
    print(f"Stock: {glazed['name']} x{glazed['stock']}, {choc['name']} x{choc['stock']}")
    order = client.post("/orders", json={"customer_name": "Usman Wajid", "items": [
        {"donut_id": glazed["id"], "quantity": 12},
        {"donut_id": choc["id"], "quantity": 3}]}).get_json()
    print(f"Order {order['id']}: dozen discount {order['dozen_discount']}, "
          f"total {order['total']}")
    preorder = client.post("/preorders", json={
        "customer_name": "Hamza", "pickup_date": "2026-12-14", "pickup_slot": "09:00",
        "items": [{"donut_id": glazed["id"], "quantity": 48}]}).get_json()
    print(f"Pre-order {preorder['id']}: {preorder['items'][0]['quantity']} glazed for "
          f"{preorder['pickup_date']} {preorder['pickup_slot']}, total {preorder['total']}")
    over = client.post("/preorders", json={
        "customer_name": "Usman Wajid", "pickup_date": "2026-12-14", "pickup_slot": "09:00",
        "items": [{"donut_id": choc["id"], "quantity": 24}]})
    print(f"Overfilling the slot -> {over.status_code}: {over.get_json()['error']}")
    print(f"Summary: {client.get('/summary').get_json()}")


if __name__ == "__main__":
    main()
