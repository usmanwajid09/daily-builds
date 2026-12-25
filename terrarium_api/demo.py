"""Demo: stock terrariums, mist a dry one, take an order."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from terrarium_api.terrarium_api import create_app


def main():
    c = create_app().test_client()
    for t in [
        {"name": "Fern Globe", "size_litres": 5, "price": 4500, "stock": 4, "humidity": 70},
        {"name": "Desert Cube", "size_litres": 3, "price": 3200, "stock": 6, "humidity": 25},
        {"name": "Rainforest Jar", "size_litres": 10, "price": 8000, "stock": 2, "humidity": 85},
    ]:
        print("added", c.post("/terrariums", json=t).get_json()["name"])
    dry = c.get("/needs-misting?threshold=40").get_json()["terrariums"]
    print("needs misting:", [t["name"] for t in dry])
    misted = c.post("/terrariums/2/mist", json={"ml": 20}).get_json()
    print(f"Desert Cube moisture after misting: {misted['moisture']}%")
    print("order:", c.post("/orders", json={"terrarium_id": 1, "qty": 2, "customer": "Usman"}).get_json())
    print("revenue:", c.get("/revenue").get_json())


if __name__ == "__main__":
    main()
