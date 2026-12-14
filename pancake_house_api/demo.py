"""Demo: build a menu, order stacks with toppings, serve, check revenue.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pancake_house_api.pancake_house_api import create_app


def main():
    client = create_app().test_client()
    buttermilk = client.post("/menu/pancakes",
                             json={"name": "Buttermilk", "price": 120}).get_json()
    client.post("/menu/pancakes", json={"name": "Buckwheat", "price": 150})
    syrup = client.post("/menu/toppings",
                        json={"name": "Maple syrup", "price": 80}).get_json()
    berries = client.post("/menu/toppings",
                          json={"name": "Berries", "price": 100}).get_json()
    menu = client.get("/menu").get_json()
    print(f"Menu: {len(menu['pancakes'])} pancakes, {len(menu['toppings'])} toppings")
    order = client.post("/orders", json={
        "customer_name": "Usman Wajid", "pancake_id": buttermilk["id"],
        "stack_size": 4, "topping_ids": [syrup["id"], berries["id"]]}).get_json()
    print(f"Order {order['id']}: stack of {order['stack_size']} + "
          f"{order['toppings']} = {order['total']} ({order['status']})")
    big = client.post("/orders", json={"customer_name": "Hamza",
                                       "pancake_id": buttermilk["id"], "stack_size": 99})
    print(f"Stack of 99 -> {big.status_code}: {big.get_json()['error']}")
    for _ in range(2):
        order = client.post(f"/orders/{order['id']}/advance").get_json()
    print(f"Order {order['id']} after advancing: {order['status']}")
    again = client.post(f"/orders/{order['id']}/advance")
    print(f"Advancing a served order -> {again.status_code}")
    revenue = client.get("/revenue/daily").get_json()
    print(f"Daily revenue {revenue['date']}: {revenue['revenue']} "
          f"from {revenue['served_orders']} served order(s)")


if __name__ == "__main__":
    main()
