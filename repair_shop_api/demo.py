"""Demo: open a repair ticket, estimate it, walk it to collected.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from repair_shop_api.app import create_app


def main():
    client = create_app().test_client()
    ticket = client.post("/tickets", json={
        "customer_name": "Usman", "device": "laptop",
        "issue": "cracked screen", "estimated_cost": 120}).get_json()
    print(f"Ticket {ticket['id']}: {ticket['device']} - {ticket['issue']} "
          f"({ticket['status']}, est. {ticket['estimated_cost']})")
    ticket = client.post(f"/tickets/{ticket['id']}/estimate",
                         json={"estimated_cost": 145.5}).get_json()
    print(f"Revised estimate after diagnosis check: {ticket['estimated_cost']}")
    for _ in range(4):
        ticket = client.post(f"/tickets/{ticket['id']}/advance").get_json()
        print(f"  -> {ticket['status']}")
    print(f"Stats: {client.get('/stats').get_json()}")


if __name__ == "__main__":
    main()
