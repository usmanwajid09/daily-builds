"""Demo: add an artist, book, clash, pay the balance, complete.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tattoo_studio_api.tattoo_studio_api import create_app


def main():
    client = create_app().test_client()
    artist = client.post("/artists", json={"name": "Ayesha Khan", "style": "blackwork",
                                           "hourly_rate": 6000}).get_json()
    print(f"Artist: {artist['name']} ({artist['style']}) at {artist['hourly_rate']}/hour")
    appt = client.post("/appointments", json={
        "customer_name": "Usman Wajid", "artist_id": artist["id"], "date": "2026-12-15",
        "start_time": "14:00", "duration_hours": 2, "design": "geometric sleeve",
        "deposit": 4000}).get_json()
    print(f"Appointment {appt['id']}: total {appt['total_price']}, "
          f"deposit {appt['deposit_paid']}, balance {appt['balance_due']}")
    clash = client.post("/appointments", json={
        "customer_name": "Hamza", "artist_id": artist["id"], "date": "2026-12-15",
        "start_time": "15:00", "duration_hours": 1})
    print(f"Overlapping booking -> {clash.status_code}: {clash.get_json()}")
    client.post(f"/appointments/{appt['id']}/deposit", json={"amount": appt["balance_due"]})
    done = client.post(f"/appointments/{appt['id']}/complete").get_json()
    print(f"Appointment {done['id']} status: {done['status']}")
    print(f"Revenue: {client.get('/revenue').get_json()}")


if __name__ == "__main__":
    main()
