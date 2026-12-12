"""Demo: quote a rush resole, add an extra charge, finish and collect.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cobbler_api.cobbler_api import create_app


def main():
    client = create_app().test_client()
    print(f"Prices: {client.get('/prices').get_json()}")
    job = client.post("/jobs", json={
        "customer_name": "Usman Wajid", "shoe_description": "brown leather boots",
        "repair_type": "resole", "pairs": 1, "rush": True}).get_json()
    print(f"Job {job['id']}: {job['repair_type']} (rush={job['rush']}) quote {job['quote']} "
          f"(status {job['status']})")
    job = client.post(f"/jobs/{job['id']}/extra-charge",
                      json={"amount": 600, "reason": "new laces and heel pads"}).get_json()
    print(f"Job {job['id']} quote after extra charge: {job['quote']}")
    for _ in range(3):
        job = client.post(f"/jobs/{job['id']}/advance").get_json()
    print(f"Job {job['id']} after advancing: {job['status']}")
    print(f"Revenue: {client.get('/revenue').get_json()}")


if __name__ == "__main__":
    main()
