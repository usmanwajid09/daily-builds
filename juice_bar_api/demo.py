"""Demo: juices with sizes, loyalty earn/redeem, daily revenue summary.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from juice_bar_api import create_app


def main():
    client = create_app().test_client()
    mango = client.post("/juices", json={"name": "Mango Tango", "base_price": 400,
                                         "ingredients": ["mango", "orange", "mint"]}).get_json()
    green = client.post("/juices", json={"name": "Green Detox", "base_price": 500,
                                         "ingredients": ["spinach", "apple", "ginger"]}).get_json()
    print(f"{mango['name']} sizes: {mango['size_prices']}")
    customer = client.post("/customers", json={"name": "Usman Wajid"}).get_json()
    order = client.post("/orders", json={"customer_id": customer["id"],
                                         "order_date": "2026-12-13", "items": [
        {"juice_id": mango["id"], "size": "large", "quantity": 2},
        {"juice_id": green["id"], "size": "small", "quantity": 1}]}).get_json()
    print(f"Order {order['id']}: subtotal {order['subtotal']}, total {order['total']}, "
          f"earned {order['earned_points']} points")
    print(f"Points balance: {client.get(f'/customers/{customer['id']}').get_json()['loyalty_points']}")
    second = client.post("/orders", json={"customer_id": customer["id"], "redeem_points": 100,
                                          "order_date": "2026-12-13", "items": [
        {"juice_id": mango["id"], "size": "medium", "quantity": 1}]}).get_json()
    print(f"Order {second['id']} after redeeming 100 points: total {second['total']}")
    print(f"Daily summary: {client.get('/summary/daily?date=2026-12-13').get_json()}")


if __name__ == "__main__":
    main()
