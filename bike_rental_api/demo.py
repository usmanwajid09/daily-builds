"""Demo: rent a bike, show unavailable rejection, return with charge.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bike_rental_api.app import create_app


def main():
    client = create_app().test_client()
    bike = client.post("/bikes", json={
        "name": "City Cruiser", "type": "city",
        "hourly_rate": 5.0}).get_json()
    rental = client.post("/rentals", json={
        "bike_id": bike["id"], "customer_name": "Usman"}).get_json()
    print(f"{rental['customer_name']} rented {bike['name']} "
          f"at {bike['hourly_rate']}/hour")
    clash = client.post("/rentals", json={
        "bike_id": bike["id"], "customer_name": "Hamza"})
    print(f"Second rental rejected: {clash.status_code} "
          f"{clash.get_json()['error']}")
    returned = client.post(f"/rentals/{rental['id']}/return",
                           json={"hours": 2.5}).get_json()
    print(f"Returned after {returned['hours']}h: charge {returned['charge']}")
    print(f"Available bikes: "
          f"{[b['name'] for b in client.get('/bikes/available').get_json()]}")
    print(f"Summary: {client.get('/summary').get_json()}")


if __name__ == "__main__":
    main()
