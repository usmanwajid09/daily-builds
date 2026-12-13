"""Demo: flavours, a cone with toppings, sold-out, bestseller summary.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ice_cream_api import create_app


def main():
    client = create_app().test_client()
    choc = client.post("/flavours", json={"name": "Chocolate", "price_per_scoop": 180,
                                          "stock_scoops": 20}).get_json()
    mango = client.post("/flavours", json={"name": "Mango", "price_per_scoop": 200,
                                           "stock_scoops": 2}).get_json()
    print(f"Flavours: {choc['name']} {choc['stock_scoops']} scoops, "
          f"{mango['name']} {mango['stock_scoops']} scoops")
    order = client.post("/orders", json={
        "customer_name": "Usman Wajid", "cone_type": "sugar",
        "toppings": ["sprinkles", "chocolate_sauce"],
        "scoops": [{"flavour_id": choc["id"], "scoops": 2},
                   {"flavour_id": mango["id"], "scoops": 1}]}).get_json()
    print(f"Order {order['id']}: cone {order['cone_price']} + toppings "
          f"{order['toppings_total']} + scoops -> total {order['total']}")
    sold_out = client.post("/orders", json={"customer_name": "Hamza", "scoops": [
        {"flavour_id": mango["id"], "scoops": 5}]})
    print(f"Ordering 5 mango scoops -> {sold_out.status_code}: {sold_out.get_json()['error']}")
    client.post("/orders", json={"customer_name": "Hamza", "cone_type": "cup",
                                 "scoops": [{"flavour_id": choc["id"], "scoops": 1}]})
    print(f"Bestsellers: {client.get('/summary/bestsellers').get_json()}")


if __name__ == "__main__":
    main()
