"""Demo: create a waitlist, join VIP/standard entries, promote and remove."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from waitlist_api.app import create_app


def main():
    client = create_app().test_client()

    waitlist = client.post(
        "/waitlists", json={"name": "Friday dinner", "capacity": 3}
    ).get_json()
    print(f"Created waitlist #{waitlist['id']}: {waitlist['name']!r} "
          f"(capacity {waitlist['capacity']})")

    ali = client.post(
        f"/waitlists/{waitlist['id']}/join",
        json={"name": "Ali", "email": "ali@example.com"},
    ).get_json()
    print(f"Ali joined at position {ali['position']} "
          f"(priority {ali['priority']})")

    sara = client.post(
        f"/waitlists/{waitlist['id']}/join",
        json={"name": "Sara", "email": "sara@example.com", "priority": "vip"},
    ).get_json()
    print(f"Sara (VIP) joined at position {sara['position']} — "
          f"jumps ahead of Ali")

    omar = client.post(
        f"/waitlists/{waitlist['id']}/join",
        json={"name": "Omar", "email": "omar@example.com"},
    ).get_json()
    print(f"Omar joined at position {omar['position']}")

    dup = client.post(
        f"/waitlists/{waitlist['id']}/join",
        json={"name": "Ali again", "email": "ali@example.com"},
    )
    print(f"Duplicate email rejected: {dup.status_code} {dup.get_json()}")

    full = client.post(
        f"/waitlists/{waitlist['id']}/join",
        json={"name": "Zara", "email": "zara@example.com"},
    )
    print(f"Joining a full waitlist rejected: {full.status_code} "
          f"{full.get_json()}")

    entries = client.get(f"/waitlists/{waitlist['id']}/entries").get_json()
    print("Waiting order: "
          + ", ".join(f"{e['position']}. {e['name']} ({e['priority']})"
                      for e in entries))

    promoted = client.post(f"/waitlists/{waitlist['id']}/promote").get_json()
    print(f"Promoted: {promoted['name']} (was position 1, "
          f"now {promoted['status']})")

    entries = client.get(f"/waitlists/{waitlist['id']}/entries").get_json()
    print("After promotion: "
          + ", ".join(f"{e['position']}. {e['name']}" for e in entries))

    removed = client.delete(
        f"/waitlists/{waitlist['id']}/entries/{omar['id']}"
    ).get_json()
    print(f"Removed: {removed['name']} (status {removed['status']})")

    entries = client.get(f"/waitlists/{waitlist['id']}/entries").get_json()
    print("After removal: "
          + ", ".join(f"{e['position']}. {e['name']}" for e in entries))

    empty = client.post("/waitlists", json={"name": "Empty list", "capacity": 2})
    empty_id = empty.get_json()["id"]
    print(f"Promoting an empty waitlist rejected: "
          f"{client.post(f'/waitlists/{empty_id}/promote').status_code} "
          f"{client.post(f'/waitlists/{empty_id}/promote').get_json()}")
    print(f"Unknown waitlist: "
          f"{client.get('/waitlists/999').status_code} "
          f"{client.get('/waitlists/999').get_json()}")


if __name__ == "__main__":
    main()
