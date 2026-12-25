"""Demo: pull list, new issue arrives, order, oversell attempt, summary."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from comic_shop_api.comic_shop_api import create_app


def main():
    client = create_app().test_client()
    pull = client.post("/pull-lists", json={
        "customer": "Usman", "series": "Starfall"}).get_json()
    print(f"pull list #{pull['id']}: {pull['customer']} -> {pull['series']}")

    comic = client.post("/comics", json={
        "title": "Starfall", "issue_number": 12, "publisher": "Nova Comics",
        "price": 4.99, "stock": 10}).get_json()
    print(f"stocked {comic['title']} #{comic['issue_number']} x{comic['stock']}"
          f" — waiting pull-list customers: {comic['pull_list_customers']}")
    variant = client.post("/comics", json={
        "title": "Moon Bakery", "issue_number": 1, "price": 3.5,
        "stock": 3}).get_json()

    order = client.post("/orders", json={
        "customer": "Usman",
        "items": [{"comic_id": comic["id"], "quantity": 2},
                  {"comic_id": variant["id"], "quantity": 1}]}).get_json()
    print(f"order #{order['id']} for {order['customer']}: "
          f"total {order['total']:.2f} ({order['status']})")

    big = client.post("/orders", json={
        "customer": "Greedy",
        "items": [{"comic_id": variant["id"], "quantity": 99}]})
    print(f"oversell attempt -> {big.status_code}: {big.get_json()['error']}")
    print("summary:", client.get("/summary").get_json())


if __name__ == "__main__":
    main()
