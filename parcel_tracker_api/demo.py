"""Demo for parcel_tracker_api: creates a parcel, moves it through the
delivery flow, and shows the timeline — plus a rejected backward
move. Run from the repo root:

    python parcel_tracker_api/demo.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from parcel_tracker_api.app import create_app


def main():
    app = create_app()
    app.config["TESTING"] = True
    client = app.test_client()

    parcel = client.post("/parcels", json={
        "recipient": "Usman Wajid", "destination": "Lahore",
        "weight_kg": 2.5}).get_json()
    print(f"Created parcel {parcel['tracking_number']} for "
          f"{parcel['recipient']} -> {parcel['destination']} "
          f"({parcel['weight_kg']} kg, status: {parcel['status']})")

    events = [
        {"status": "picked_up", "location": "Vehari Hub"},
        {"status": "in_transit", "location": "Lahore Depot"},
        {"status": "out_for_delivery", "location": "Lahore"},
    ]
    for event in events:
        updated = client.post(
            f"/parcels/{parcel['id']}/events", json=event).get_json()
        print(f"  - {event['status']} at {event['location']} "
              f"(now: {updated['status']})")

    tracked = client.get(f"/parcels/{parcel['id']}").get_json()
    print(f"\nTimeline for {tracked['tracking_number']}:")
    for event in tracked["events"]:
        print(f"  - {event['status']} at {event['location']}")

    backward = client.post(f"/parcels/{parcel['id']}/events", json={
        "status": "picked_up", "location": "Vehari Hub"})
    print(f"\nBackward move -> {backward.status_code}: "
          f"{backward.get_json()['error']}")

    delivered = client.post(f"/parcels/{parcel['id']}/events", json={
        "status": "delivered", "location": "Lahore"}).get_json()
    print(f"Delivered: {delivered['status']}")
    in_transit = client.get(
        "/parcels", query_string={"status": "delivered"}).get_json()
    print(f"Parcels with status 'delivered': {len(in_transit)}")

    missing = client.get("/parcels/99")
    print(f"Unknown parcel -> {missing.status_code}: "
          f"{missing.get_json()['error']}")


if __name__ == "__main__":
    main()
