"""Demo: book a deep dive with rented gear, hit the cert/depth rules."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from diving_school_api.diving_school_api import create_app


def main():
    client = create_app().test_client()
    course = client.post("/courses", json={
        "name": "Open Water Diver", "max_depth_m": 18, "price": 350,
        "capacity": 6}).get_json()
    wreck = client.post("/dives", json={
        "site": "SS Thistlegorm wreck", "date": "2026-12-28",
        "max_depth_m": 30, "price": 120, "capacity": 4,
        "required_certification": "advanced"}).get_json()
    bcd = client.post("/gear", json={
        "name": "BCD", "rental_price": 15, "stock": 3}).get_json()
    print(f"course #{course['id']} {course['name']} "
          f"({course['max_depth_m']:g} m), dive #{wreck['id']} "
          f"{wreck['site']} ({wreck['max_depth_m']:g} m, "
          f"needs {wreck['required_certification']})")

    # An Open Water diver (18 m limit) may not join the 30 m wreck dive.
    refused = client.post("/bookings", json={
        "customer": "Usman", "certification": "open_water",
        "dive_id": wreck["id"]})
    print(f"open_water on 30 m wreck -> {refused.status_code}: "
          f"{refused.get_json()['error']}")

    booking = client.post("/bookings", json={
        "customer": "Usman", "certification": "advanced",
        "dive_id": wreck["id"],
        "gear": [{"gear_id": bcd["id"], "quantity": 1}]}).get_json()
    print(f"booking #{booking['id']} for {booking['customer']}: "
          f"total {booking['total']:.2f} "
          f"(dive {booking['activity_price']:.2f} + gear "
          f"{booking['gear_total']:.2f}), BCD stock now "
          f"{client.get('/gear/' + str(bcd['id'])).get_json()['stock']}")
    print("summary:", client.get("/summary").get_json())


if __name__ == "__main__":
    main()
