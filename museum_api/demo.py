"""Demo: add an exhibition, buy tickets, show sold-out and refund.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from museum_api.app import create_app


def main():
    client = create_app().test_client()
    exhibition = client.post("/exhibitions", json={
        "title": "Ancient Egypt", "capacity": 10,
        "ticket_price": 12.0}).get_json()
    ticket = client.post(f"/exhibitions/{exhibition['id']}/tickets", json={
        "buyer_name": "Usman", "quantity": 4}).get_json()
    print(f"{ticket['buyer_name']} bought {ticket['quantity']} tickets "
          f"for {exhibition['title']}: total {ticket['total_price']}")
    sold_out = client.post(f"/exhibitions/{exhibition['id']}/tickets", json={
        "buyer_name": "Hamza", "quantity": 8})
    print(f"Over-capacity purchase rejected: {sold_out.status_code} "
          f"{sold_out.get_json()['error']}")
    cancelled = client.post(f"/tickets/{ticket['id']}/cancel").get_json()
    print(f"Cancelled ticket {cancelled['id']}: refund {cancelled['refund']}")
    print(f"Summary: {client.get('/summary').get_json()}")


if __name__ == "__main__":
    main()
