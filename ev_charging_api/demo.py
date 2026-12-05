"""Demo: run a full charge through the EV charging API via test client.

Creates a station, adds a CCS connector, starts a session, stops it
with 20 kWh delivered, and prints the bill (20 kWh x $0.50/kWh = $10.00).
No server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ev_charging_api.app import create_app


def main():
    client = create_app().test_client()

    station = client.post(
        "/stations",
        json={
            "name": "Downtown Fast Charge",
            "location": "123 Main St, Lahore",
            "rate_per_kwh": 0.50,
        },
    ).get_json()
    print(f"Created station: {station}")

    connector = client.post(
        f"/stations/{station['id']}/connectors",
        json={"type": "CCS", "power_kw": 150},
    ).get_json()
    print(f"Added connector: {connector}")

    before = client.get(
        f"/stations/{station['id']}/availability"
    ).get_json()
    print(f"Availability before session: {before}")

    session = client.post(
        "/sessions",
        json={
            "station_id": station["id"],
            "connector_id": connector["id"],
            "vehicle_id": "EV-1234",
        },
    ).get_json()
    print(f"Started session: {session}")

    during = client.get(
        f"/stations/{station['id']}/availability"
    ).get_json()
    print(f"Availability during session: {during}")

    stopped = client.post(
        f"/sessions/{session['id']}/stop", json={"kwh_delivered": 20}
    ).get_json()
    print(f"Stopped session: {stopped}")
    print(
        f"Billed: {stopped['kwh_delivered']} kWh at "
        f"${station['rate_per_kwh']:.2f}/kWh = ${stopped['cost']:.2f}"
    )

    after = client.get(
        f"/stations/{station['id']}/availability"
    ).get_json()
    print(f"Availability after session: {after}")


if __name__ == "__main__":
    main()
