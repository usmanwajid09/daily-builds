"""Demo: book eye tests, show overlap rejection and completion.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from optician_api.app import create_app


def main():
    client = create_app().test_client()
    optometrist = client.post("/optometrists", json={"name": "Dr Sara"}).get_json()
    appt = client.post("/appointments", json={
        "patient_name": "Usman", "optometrist_id": optometrist["id"],
        "date": "2026-12-10", "time": "10:00",
        "test_type": "routine"}).get_json()
    print(f"{appt['patient_name']} {appt['test_type']} eye test with "
          f"{optometrist['name']} at {appt['time']}: fee {appt['fee']}")
    clash = client.post("/appointments", json={
        "patient_name": "Hamza", "optometrist_id": optometrist["id"],
        "date": "2026-12-10", "time": "10:15", "test_type": "child"})
    print(f"Overlapping booking rejected: {clash.status_code} "
          f"{clash.get_json()['error']}")
    done = client.post(f"/appointments/{appt['id']}/complete").get_json()
    print(f"Appointment {done['id']} is now {done['status']}")
    day = client.get("/appointments?date=2026-12-10").get_json()
    print(f"Appointments on 2026-12-10: {len(day)}")


if __name__ == "__main__":
    main()
