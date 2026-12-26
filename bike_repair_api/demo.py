"""Demo: urgent overhaul, daily capacity, start/complete, revenue.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bike_repair_api.bike_repair_api import create_app


def main():
    client = create_app().test_client()
    print(f"Services: {client.get('/services').get_json()}")
    job = client.post("/jobs", json={
        "customer_name": "Usman Wajid", "service": "full_overhaul",
        "bike_type": "road", "date": "2026-12-28", "urgent": True,
        "parts_cost": 4000}).get_json()
    print(f"Job {job['id']}: {job['service']} on a {job['bike_type']} bike, "
          f"urgent={job['urgent']}, parts {job['parts_cost']}, price {job['price']}")
    for name in ("Hamza", "Ali", "Sara"):
        client.post("/jobs", json={"customer_name": name, "service": "tune_up",
                                   "bike_type": "hybrid", "date": "2026-12-28"})
    full = client.post("/jobs", json={"customer_name": "Late", "service": "puncture",
                                      "bike_type": "kids", "date": "2026-12-28"})
    print(f"Fifth job same day -> {full.status_code}: {full.get_json()}")
    client.post(f"/jobs/{job['id']}/start")
    done = client.post(f"/jobs/{job['id']}/complete").get_json()
    print(f"Job {done['id']} {done['status']}")
    print(f"Revenue: {client.get('/revenue').get_json()}")


if __name__ == "__main__":
    main()
