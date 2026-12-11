"""Demo: stock a car, book a test drive, then sell it.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from car_dealership_api.app import create_app


def main():
    client = create_app().test_client()
    car = client.post("/cars", json={
        "make": "Toyota", "model": "Corolla", "year": 2022,
        "price": 18500, "mileage": 32000}).get_json()
    print(f"In stock: {car['year']} {car['make']} {car['model']} "
          f"at £{car['price']:.2f}")
    booking = client.post(f"/cars/{car['id']}/test-drives", json={
        "customer": "Omar", "slot": "Sat 10:00"}).get_json()
    print(f"Test drive booked for {booking['customer']} at {booking['slot']}")
    clash = client.post(f"/cars/{car['id']}/test-drives", json={
        "customer": "Lena", "slot": "Sat 10:00"})
    print(f"Same slot again: {clash.status_code} "
          f"({clash.get_json()['error']})")
    sold = client.post(f"/cars/{car['id']}/sell", json={
        "buyer": "Omar", "sale_price": 17950}).get_json()
    print(f"Sold to {sold['buyer']} for £{sold['sale_price']:.2f}; "
          f"{sold['test_drives_cancelled']} test drive(s) cancelled")
    print(f"Revenue: {client.get('/revenue').get_json()}")


if __name__ == "__main__":
    main()
