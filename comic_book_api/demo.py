"""Demo: customers subscribe to a series, a new issue arrives and is
pulled for them, then one copy is picked up at the counter.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from comic_book_api.comic_book_api import create_app


def main():
    client = create_app().test_client()
    usman = client.post("/customers", json={"name": "Usman Wajid"}).get_json()
    hamza = client.post("/customers", json={"name": "Hamza"}).get_json()
    for customer in (usman, hamza):
        client.post("/subscriptions",
                    json={"customer_id": customer["id"], "series": "Spider-Man"})
    client.post("/subscriptions",
                json={"customer_id": usman["id"], "series": "Batman"})
    print(f"Usman's pull list: "
          f"{client.get(f'/customers/{usman['id']}/pull-list').get_json()['subscriptions']}")
    arrival = client.post("/arrivals", json={
        "series": "Spider-Man", "issue_number": 42,
        "price": 900, "copies": 5}).get_json()
    print(f"Spider-Man #42 arrived: {len(arrival['pull_copies'])} pull copies, "
          f"{arrival['comic']['shelf_stock']} on the shelf")
    short = client.post("/arrivals", json={"series": "Batman", "issue_number": 7,
                                           "price": 850, "copies": 0})
    print(f"Arrival with no copies -> {short.status_code}: {short.get_json()['error']}")
    copy = arrival["pull_copies"][0]
    picked = client.post(f"/pull-copies/{copy['id']}/pickup").get_json()
    print(f"Pull copy {picked['id']} for customer {picked['customer_id']}: {picked['status']}")
    waiting = client.get("/pull-copies?status=awaiting_pickup").get_json()
    print(f"Still awaiting pickup: {len(waiting)} copy/copies")


if __name__ == "__main__":
    main()
