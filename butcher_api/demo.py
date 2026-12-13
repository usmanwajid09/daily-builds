"""Demo: stock cuts, order by weight, oversell, cancel restores stock.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from butcher_api import create_app


def main():
    client = create_app().test_client()
    beef = client.post("/cuts", json={"name": "Beef Steak", "price_per_kg": 2400,
                                      "stock_kg": 10}).get_json()
    chicken = client.post("/cuts", json={"name": "Chicken Breast", "price_per_kg": 1100,
                                         "stock_kg": 8}).get_json()
    print(f"Cuts: {beef['name']} {beef['stock_kg']}kg @ {beef['price_per_kg']}/kg, "
          f"{chicken['name']} {chicken['stock_kg']}kg @ {chicken['price_per_kg']}/kg")
    order = client.post("/orders", json={"customer_name": "Usman Wajid", "items": [
        {"cut_id": beef["id"], "weight_kg": 1.5},
        {"cut_id": chicken["id"], "weight_kg": 2}]}).get_json()
    print(f"Order {order['id']} total: {order['total']} (status {order['status']})")
    too_much = client.post("/orders", json={"customer_name": "Hamza", "items": [
        {"cut_id": beef["id"], "weight_kg": 99}]})
    print(f"Overselling beef -> {too_much.status_code}: {too_much.get_json()['error']}")
    client.post(f"/orders/{order['id']}/complete")
    second = client.post("/orders", json={"customer_name": "Hamza", "items": [
        {"cut_id": chicken["id"], "weight_kg": 1}]}).get_json()
    client.post(f"/orders/{second['id']}/cancel")
    print(f"Chicken stock after cancelled order restored: "
          f"{client.get(f'/cuts/{chicken['id']}').get_json()['stock_kg']}kg")
    print(f"Summary: {client.get('/summary').get_json()}")


if __name__ == "__main__":
    main()
