"""Demo for flight_tracker_api: adds flights, searches by route and
flight number, updates a delay, and prints per-airline on-time stats.
Run from the repo root:

    python flight_tracker_api/demo.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flight_tracker_api.app import create_app


def main():
    app = create_app()
    app.config["TESTING"] = True
    client = app.test_client()

    flights = [
        {"flight_number": "PK301", "airline": "PIA", "origin": "LHE", "destination": "ISB",
         "departure": "2026-12-02T09:00", "arrival": "2026-12-02T10:00", "status": "on_time"},
        {"flight_number": "PK302", "airline": "PIA", "origin": "LHE", "destination": "KHI",
         "departure": "2026-12-02T11:00", "arrival": "2026-12-02T12:45", "status": "delayed", "delay_minutes": 45},
        {"flight_number": "ER701", "airline": "SereneAir", "origin": "LHE", "destination": "ISB",
         "departure": "2026-12-02T14:00", "arrival": "2026-12-02T15:00", "status": "on_time", "delay_minutes": 10},
        {"flight_number": "ER702", "airline": "SereneAir", "origin": "ISB", "destination": "KHI",
         "departure": "2026-12-02T16:00", "arrival": "2026-12-02T17:30", "status": "arrived", "delay_minutes": 5},
        {"flight_number": "PK303", "airline": "PIA", "origin": "ISB", "destination": "LHE",
         "departure": "2026-12-02T18:00", "arrival": "2026-12-02T19:00", "status": "scheduled"},
    ]
    created = [client.post("/flights", json=f).get_json() for f in flights]
    print(f"Added {len(created)} flights.")

    route = client.get("/flights", query_string={"origin": "LHE", "destination": "ISB"}).get_json()
    print(f"\nFlights LHE -> ISB: {len(route)}")
    for f in route:
        print(f"  - {f['flight_number']} ({f['airline']}): {f['status']}, delay {f['delay_minutes']} min")

    lookup = client.get("/flights", query_string={"flight_number": "PK302"}).get_json()
    print(f"\nSearch by flight number PK302: {lookup[0]['status']}, delay {lookup[0]['delay_minutes']} min")
    client.patch(f"/flights/{lookup[0]['id']}/status", json={"status": "departed", "delay_minutes": 50})
    updated = client.get(f"/flights/{lookup[0]['id']}").get_json()
    print(f"Updated PK302 -> {updated['status']}, delay {updated['delay_minutes']} min, on_time={updated['on_time']}")

    print("\nOn-time % per airline:")
    for row in client.get("/stats/airlines").get_json():
        print(f"  - {row['airline']}: {row['on_time']}/{row['flights']} on time ({row['on_time_pct']}%)")


if __name__ == "__main__":
    main()
