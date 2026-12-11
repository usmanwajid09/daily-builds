"""Demo: quote, submit, advance and collect a print job.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from print_shop_api.app import create_app


def main():
    client = create_app().test_client()
    spec = {"pages": 40, "copies": 3, "colour": True, "binding": "spiral"}
    quote = client.post("/quote", json=spec).get_json()
    print(f"Quote for {spec['pages']} colour pages x{spec['copies']} "
          f"spiral-bound: £{quote['price']:.2f}")
    job = client.post("/jobs", json={"customer": "Aisha", **spec}).get_json()
    print(f"Job {job['id']} for {job['customer']}: {job['status']}, "
          f"£{job['price']:.2f}")
    for _ in range(3):
        job = client.post(f"/jobs/{job['id']}/advance").get_json()
        print(f"  -> {job['status']}")
    print(f"Revenue: {client.get('/revenue').get_json()}")


if __name__ == "__main__":
    main()
