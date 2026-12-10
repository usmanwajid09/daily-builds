"""Demo: enrol children, fill a room, waitlist and promote on withdraw.

Runs against Flask's test client — no server is started. The demo
uses a tiny infant-room capacity so the waitlist kicks in quickly.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from childcare_api.app import create_app


def main():
    client = create_app(capacities={"infant": 1}).test_client()
    first = client.post("/children", json={
        "name": "Ayaan", "age": 1, "guardian_name": "Fatima"}).get_json()
    print(f"{first['name']} (age {first['age']}, {first['age_group']}): "
          f"{first['status']}")
    second = client.post("/children", json={
        "name": "Zara", "age": 0, "guardian_name": "Bilal"}).get_json()
    print(f"{second['name']} (age {second['age']}, {second['age_group']}): "
          f"{second['status']} (room full)")
    withdrawn = client.post(f"/children/{first['id']}/withdraw").get_json()
    print(f"{withdrawn['name']} withdrawn; promoted from waitlist: "
          f"{withdrawn['promoted']['name']}")
    roster = client.get("/roster").get_json()
    names = {group: [c["name"] for c in kids] for group, kids in roster.items()}
    print(f"Roster: {names}")
    print(f"Summary: {client.get('/summary').get_json()}")


if __name__ == "__main__":
    main()
