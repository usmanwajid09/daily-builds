"""Demo: emergency leak call-out, double-booking clash, complete, revenue.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from plumber_dispatch_api.plumber_dispatch_api import create_app


def main():
    client = create_app().test_client()
    print(f"Rates: {client.get('/rates').get_json()}")
    job = client.post("/jobs", json={
        "customer_name": "Usman Wajid", "address": "12 Main Boulevard, Lahore",
        "issue": "leak", "plumber": "Imran", "date": "2026-12-26",
        "time": "21:00", "estimated_hours": 2, "priority": "emergency"}).get_json()
    print(f"Job {job['id']}: {job['issue']} for {job['customer_name']}, "
          f"{job['plumber']} dispatched, {job['priority']}, price {job['price']}")
    clash = client.post("/jobs", json={
        "customer_name": "Hamza", "address": "4 Canal Road", "issue": "blockage",
        "plumber": "Imran", "date": "2026-12-26", "time": "21:00"})
    print(f"Same plumber, same slot -> {clash.status_code}: {clash.get_json()}")
    other = client.post("/jobs", json={
        "customer_name": "Hamza", "address": "4 Canal Road", "issue": "blockage",
        "plumber": "Shahid", "date": "2026-12-26", "time": "21:00"}).get_json()
    print(f"Job {other['id']}: {other['plumber']} takes the blockage instead, "
          f"price {other['price']}")
    done = client.post(f"/jobs/{job['id']}/complete").get_json()
    print(f"Job {done['id']} {done['status']}")
    print(f"Revenue: {client.get('/revenue').get_json()}")


if __name__ == "__main__":
    main()
