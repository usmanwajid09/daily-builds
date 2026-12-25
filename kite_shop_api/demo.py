"""Demo: stock kites, filter by wind, place orders via test client."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kite_shop_api.kite_shop_api import create_app


def main():
    c = create_app().test_client()
    for kite in [
        {"name": "Delta Breeze", "wind_min": 8, "wind_max": 25, "price": 3500, "stock": 5},
        {"name": "Storm Foil", "wind_min": 20, "wind_max": 45, "price": 12000, "stock": 2},
        {"name": "Indoor Glider", "wind_min": 0, "wind_max": 6, "price": 2200, "stock": 3},
    ]:
        print("added", c.post("/kites", json=kite).get_json()["name"])
    flyable = c.get("/kites?wind=18").get_json()["kites"]
    print("flyable at 18 km/h:", [k["name"] for k in flyable])
    order = c.post("/orders", json={"kite_id": 1, "qty": 2, "customer": "Usman"})
    print("order:", order.get_json())
    print("oversell status:", c.post("/orders", json={"kite_id": 2, "qty": 9, "customer": "Ali"}).status_code)
    print("revenue:", c.get("/revenue").get_json())


if __name__ == "__main__":
    main()
