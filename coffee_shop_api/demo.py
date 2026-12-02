"""Demo for coffee_shop_api: builds a menu, places orders, moves them
through the status flow, and prints daily revenue. Run from the repo root:

    python coffee_shop_api/demo.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from coffee_shop_api.app import create_app


def main():
    app = create_app()
    app.config["TESTING"] = True
    client = app.test_client()

    menu = [
        {"name": "Espresso", "prices": {"small": 250, "medium": 350, "large": 450}},
        {"name": "Cappuccino", "prices": {"small": 300, "medium": 400, "large": 500}},
        {"name": "Latte", "prices": {"small": 350, "medium": 450, "large": 550}},
    ]
    items = [client.post("/menu", json=m).get_json() for m in menu]
    print(f"Menu has {len(items)} items:")
    for item in items:
        print(f"  - {item['name']}: {item['prices']}")

    orders = [
        client.post("/orders", json={"item_id": items[0]["id"], "size": "medium", "quantity": 2}).get_json(),
        client.post("/orders", json={"item_id": items[1]["id"], "size": "large", "quantity": 1}).get_json(),
        client.post("/orders", json={"item_id": items[2]["id"], "size": "small", "quantity": 3}).get_json(),
    ]
    print(f"\nPlaced {len(orders)} orders:")
    for o in orders:
        print(f"  - order {o['id']}: {o['quantity']}x {o['size']} {o['item_name']} = {o['total']} ({o['status']})")

    # First order goes all the way to picked up; second stops at ready.
    for status in ("preparing", "ready", "picked_up"):
        client.patch(f"/orders/{orders[0]['id']}/status", json={"status": status})
    for status in ("preparing", "ready"):
        client.patch(f"/orders/{orders[1]['id']}/status", json={"status": status})
    print("\nOrder statuses after updates:")
    for o in client.get("/orders").get_json():
        print(f"  - order {o['id']}: {o['item_name']} ({o['size']}) -> {o['status']}")

    revenue = client.get("/revenue").get_json()
    print(
        f"\nRevenue for {revenue['date']}: {revenue['revenue']} "
        f"from {revenue['picked_up_orders']} picked-up order(s)."
    )


if __name__ == "__main__":
    main()
