"""Demo: fill a gym class, waitlist a member, promote on cancel.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gym_class_api.app import create_app


def main():
    client = create_app().test_client()
    cls = client.post("/classes", json={"name": "Spin", "instructor": "Ali", "day": "monday",
                                        "time": "07:00", "capacity": 2}).get_json()
    print(f"Class {cls['id']}: {cls['name']} with {cls['instructor']}, capacity {cls['capacity']}")
    for name in ("Usman", "Hamza", "Sara"):
        print(f"Book {name}: {client.post(f'/classes/{cls['id']}/book', json={'member_name': name}).get_json()}")
    print(f"Cancel Usman: {client.post(f'/classes/{cls['id']}/cancel', json={'member_name': 'Usman'}).get_json()}")
    print(f"Roster: {client.get(f'/classes/{cls['id']}/roster').get_json()}")


if __name__ == "__main__":
    main()
