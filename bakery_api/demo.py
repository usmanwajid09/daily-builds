"""Demo: stock items, place an order, advance it, check low stock.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bakery_api.app import create_app


def main():
    client = create_app().test_client()
    croissant = client.post("/items", json={"name": "Croissant", "price": 350, "stock": 10}).get_json()
    cake = client.post("/items", json={"name": "Chocolate Cake", "price": 2500, "stock": 3}).get_json()
    print(f"Items: {croissant['name']} x{croissant['stock']}, {cake['name']} x{cake['stock']}")
    order = client.post("/orders", json={"customer_name": "Usman Wajid", "items": [
        {"item_id": croissant["id"], "quantity": 4},
        {"item_id": cake["id"], "quantity": 1}]}).get_json()
    print(f"Order {order['id']} total: {order['total']} (status {order['status']})")
    too_many = client.post("/orders", json={"customer_name": "Hamza", "items": [
        {"item_id": cake["id"], "quantity": 99}]})
    print(f"Overselling cake -> {too_many.status_code}: {too_many.get_json()}")
    for _ in range(3):
        order = client.post(f"/orders/{order['id']}/advance").get_json()
    print(f"Order {order['id']} after advancing: {order['status']}")
    low = client.get("/items/low-stock?threshold=5").get_json()
    print(f"Low stock (<=5): {[(i['name'], i['stock']) for i in low]}")


if __name__ == "__main__":
    main()
