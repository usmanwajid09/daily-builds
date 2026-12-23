"""Demo: brew two batches, sell pints in the taproom, print the summary."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from brewery_api.brewery_api import create_app


def main():
    client = create_app().test_client()
    ipa = client.post("/beers", json={
        "name": "Monsoon IPA", "style": "IPA", "abv": 6.5,
        "price_per_pint": 6.0}).get_json()
    stout = client.post("/beers", json={
        "name": "Midnight Stout", "style": "Stout", "abv": 5.2,
        "price_per_pint": 5.5, "stock_pints": 40}).get_json()
    batch = client.post("/batches", json={
        "beer_id": ipa["id"], "volume_pints": 120,
        "brew_date": "2026-12-20"}).get_json()
    print(f"brewed batch #{batch['id']}: {batch['volume_pints']} pints of "
          f"{ipa['name']}, stock now {batch['stock_pints']}")
    order = client.post("/orders", json={
        "customer": "Usman",
        "items": [{"beer_id": ipa["id"], "pints": 4},
                  {"beer_id": stout["id"], "pints": 2}]}).get_json()
    print(f"order #{order['id']} for {order['customer']}: "
          f"total {order['total']:.2f} ({order['status']})")
    big = client.post("/orders", json={
        "customer": "Greedy", "items": [{"beer_id": stout["id"],
                                         "pints": 999}]})
    print(f"oversell attempt -> {big.status_code}: "
          f"{big.get_json()['error']}")
    print("summary:", client.get("/summary").get_json())


if __name__ == "__main__":
    main()
