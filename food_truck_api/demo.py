"""Demo: menu, location slot, serve an order, daily revenue.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from food_truck_api.app import create_app


def main():
    client = create_app().test_client()
    burger = client.post("/menu", json={"name": "Smash Burger", "price": 650}).get_json()
    fries = client.post("/menu", json={"name": "Loaded Fries", "price": 400, "category": "side"}).get_json()
    print(f"Menu: {burger['name']} {burger['price']}, {fries['name']} {fries['price']}")
    slot = client.post("/locations", json={
        "date": "2026-12-20", "location": "Liberty Market",
        "start_time": "12:00", "end_time": "22:00"}).get_json()
    print(f"Location {slot['date']}: {slot['location']} {slot['start_time']}-{slot['end_time']}")
    order = client.post("/orders", json={"customer_name": "Usman Wajid", "date": "2026-12-20",
        "items": [{"item_id": burger["id"], "quantity": 2},
                  {"item_id": fries["id"], "quantity": 1}]}).get_json()
    print(f"Order {order['id']} total: {order['total']} (status {order['status']})")
    for _ in range(3):
        order = client.post(f"/orders/{order['id']}/advance").get_json()
    print(f"Order {order['id']} after advancing: {order['status']}")
    revenue = client.get("/revenue?date=2026-12-20").get_json()
    print(f"Revenue 2026-12-20: {revenue['revenue']} from {revenue['served_orders']} served order(s)")


if __name__ == "__main__":
    main()
