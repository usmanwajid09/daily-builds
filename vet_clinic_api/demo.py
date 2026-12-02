"""Demo for vet_clinic_api: adds owners and pets, books appointments
(including a double-booking attempt), and prints visit history.
Run from the repo root:

    python vet_clinic_api/demo.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vet_clinic_api.app import create_app


def main():
    app = create_app()
    app.config["TESTING"] = True
    client = app.test_client()

    owners = [
        client.post("/owners", json={"name": "Usman", "phone": "0300-1111111"}).get_json(),
        client.post("/owners", json={"name": "Ayesha", "phone": "0300-2222222"}).get_json(),
    ]
    print(f"Registered {len(owners)} owners.")

    pets = [
        client.post("/pets", json={"owner_id": owners[0]["id"], "name": "Simba", "species": "cat", "age": 3}).get_json(),
        client.post("/pets", json={"owner_id": owners[1]["id"], "name": "Bruno", "species": "dog", "age": 5}).get_json(),
    ]
    print(f"Registered {len(pets)} pets:")
    for p in pets:
        print(f"  - {p['name']} ({p['species']}, {p['age']} yrs)")

    first = client.post(
        "/appointments",
        json={"pet_id": pets[0]["id"], "vet": "Dr. Sana", "date": "2026-12-03",
              "start_time": "10:00", "duration_min": 30},
    )
    print(f"\nBooked appointment {first.get_json()['id']} for Simba with Dr. Sana at 10:00.")
    clash = client.post(
        "/appointments",
        json={"pet_id": pets[1]["id"], "vet": "Dr. Sana", "date": "2026-12-03",
              "start_time": "10:15", "duration_min": 30},
    )
    print(f"Double-booking attempt at 10:15 with Dr. Sana -> {clash.status_code} {clash.get_json()}")
    second = client.post(
        "/appointments",
        json={"pet_id": pets[1]["id"], "vet": "Dr. Sana", "date": "2026-12-03",
              "start_time": "11:00", "duration_min": 30},
    ).get_json()
    print(f"Booked appointment {second['id']} for Bruno with Dr. Sana at 11:00.")

    client.post(f"/appointments/{first.get_json()['id']}/notes", json={"note": "Annual vaccination given."})
    client.patch(f"/appointments/{first.get_json()['id']}/status", json={"status": "completed"})
    print("\nSimba's visit history:")
    for visit in client.get(f"/pets/{pets[0]['id']}/visits").get_json():
        print(
            f"  - {visit['date']} {visit['start_time']} with {visit['vet']}: "
            f"{visit['status']}, notes: {visit['notes']}"
        )

    day = client.get("/appointments", query_string={"date": "2026-12-03"}).get_json()
    print(f"\nAppointments on 2026-12-03: {len(day)}")


if __name__ == "__main__":
    main()
