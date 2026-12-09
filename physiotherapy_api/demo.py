"""Demo: book physio appointments, show a conflict, complete one, list patients.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from physiotherapy_api.app import create_app


def main():
    client = create_app().test_client()
    therapist = client.post("/therapists", json={"name": "Ayesha", "specialty": "sports"}).get_json()
    appt = client.post("/appointments", json={
        "patient_name": "Usman", "therapist_id": therapist["id"],
        "date": "2026-12-10", "time": "10:00", "reason": "knee rehab"}).get_json()
    print(f"Booked: {appt['patient_name']} with {therapist['name']} "
          f"{appt['date']} {appt['time']} ({appt['duration_minutes']} min, {appt['status']})")
    clash = client.post("/appointments", json={
        "patient_name": "Hamza", "therapist_id": therapist["id"],
        "date": "2026-12-10", "time": "10:30"})
    print(f"Overlapping booking rejected: {clash.status_code} {clash.get_json()['error']}")
    done = client.post(f"/appointments/{appt['id']}/complete").get_json()
    print(f"After session: appointment {done['id']} is {done['status']}")
    print(f"Patients: {client.get('/patients').get_json()}")


if __name__ == "__main__":
    main()
