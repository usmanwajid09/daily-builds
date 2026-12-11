"""Demo: emergency lockout, assign a technician, complete with parts.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from locksmith_api.app import create_app


def main():
    client = create_app().test_client()
    tech = client.post("/technicians", json={"name": "Sam"}).get_json()
    job = client.post("/requests", json={
        "customer": "Priya", "address": "12 Rosewood Ave",
        "service": "lockout", "emergency": True}).get_json()
    print(f"Emergency {job['service']} for {job['customer']}: "
          f"call-out £{job['charge']:.2f}, status {job['status']}")
    job = client.post(f"/requests/{job['id']}/assign",
                      json={"technician_id": tech["id"]}).get_json()
    print(f"Assigned to {tech['name']}: {job['status']}")
    job = client.post(f"/requests/{job['id']}/complete",
                      json={"parts_cost": 18.50}).get_json()
    print(f"Completed: £{job['charge']:.2f} call-out + "
          f"£{job['parts_cost']:.2f} parts = £{job['total']:.2f}")
    print(f"Revenue: {client.get('/revenue').get_json()}")


if __name__ == "__main__":
    main()
