"""Demo: book grooming appointments, show size-based pricing and conflicts.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pet_grooming_api.app import create_app


def main():
    client = create_app().test_client()
    groomer = client.post("/groomers", json={"name": "Sara"}).get_json()
    appt = client.post("/appointments", json={
        "pet_name": "Bruno", "owner_name": "Usman", "pet_size": "large",
        "service": "full_groom", "groomer_id": groomer["id"],
        "date": "2026-12-10", "time": "10:00"}).get_json()
    print(f"{appt['pet_name']} ({appt['pet_size']}) {appt['service']} with "
          f"{groomer['name']}: price {appt['price']}, {appt['duration_minutes']} min")
    clash = client.post("/appointments", json={
        "pet_name": "Milo", "owner_name": "Hamza", "pet_size": "small",
        "service": "bath", "groomer_id": groomer["id"],
        "date": "2026-12-10", "time": "10:30"})
    print(f"Overlapping booking rejected: {clash.status_code} {clash.get_json()['error']}")
    done = client.post(f"/appointments/{appt['id']}/complete").get_json()
    print(f"Appointment {done['id']} is now {done['status']}")
    print(f"Pricing: {client.get('/pricing').get_json()}")


if __name__ == "__main__":
    main()
