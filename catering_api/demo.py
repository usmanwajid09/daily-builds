"""Demo: book a wedding, pay the deposit, list upcoming events.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from catering_api.app import create_app


def main():
    client = create_app().test_client()
    order = client.post("/orders", json={
        "customer": "Hannah", "event_date": "2027-06-12",
        "menu": "premium", "guests": 80}).get_json()
    print(f"{order['customer']}'s {order['event_date']} event: "
          f"{order['guests']} guests x £{order['per_head']:.2f} "
          f"= £{order['total']:.2f}, deposit due £{order['deposit_due']:.2f} "
          f"({order['status']})")
    order = client.post(f"/orders/{order['id']}/deposit",
                        json={"amount": order["deposit_due"]}).get_json()
    print(f"Deposit paid £{order['deposit_paid']:.2f}: {order['status']}, "
          f"balance £{order['balance_due']:.2f}")
    upcoming = client.get("/upcoming").get_json()
    print(f"Upcoming: {[(o['event_date'], o['customer']) for o in upcoming]}")
    print(f"Revenue: {client.get('/revenue').get_json()}")


if __name__ == "__main__":
    main()
