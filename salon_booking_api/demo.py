"""Demo: create a service and stylist, book a slot, reject a double-booking."""
import os
import sys
from datetime import date, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from salon_booking_api.app import create_app


def main():
    client = create_app().test_client()
    tomorrow = (date.today() + timedelta(days=1)).isoformat()

    haircut = client.post("/services", json={
        "name": "Haircut", "duration_minutes": 45, "price": 1500}).get_json()
    print(f"Created service #{haircut['id']}: {haircut['name']} "
          f"({haircut['duration_minutes']} min, Rs {haircut['price']})")

    stylist = client.post("/stylists", json={
        "name": "Ayesha", "specialties": ["Haircut", "Colour"]}).get_json()
    print(f"Created stylist #{stylist['id']}: {stylist['name']} "
          f"({', '.join(stylist['specialties'])})")

    first = client.post("/bookings", json={
        "service_id": haircut["id"], "stylist_id": stylist["id"],
        "customer_name": "Usman", "date": tomorrow, "start_time": "10:00"}).get_json()
    print(f"Booked #{first['id']}: {first['customer_name']}, {first['date']} "
          f"{first['start_time']}-{first['end_time']} (Rs {first['price']})")

    clash = client.post("/bookings", json={
        "service_id": haircut["id"], "stylist_id": stylist["id"],
        "customer_name": "Ali", "date": tomorrow, "start_time": "10:30"})
    print(f"Double-booking at 10:30 rejected: {clash.status_code} "
          f"{clash.get_json()['error']}")

    second = client.post("/bookings", json={
        "service_id": haircut["id"], "stylist_id": stylist["id"],
        "customer_name": "Sara", "date": tomorrow, "start_time": "11:00"}).get_json()
    print(f"Booked #{second['id']}: {second['customer_name']}, {second['date']} "
          f"{second['start_time']}-{second['end_time']}")

    avail = client.get(
        f"/stylists/{stylist['id']}/availability?date={tomorrow}").get_json()
    slots = ", ".join(
        f"{s['start_time']}-{s['end_time']}" for s in avail["booked_slots"])
    print(f"Stylist {stylist['name']} booked slots on {tomorrow}: {slots}")

    total = client.get("/bookings").get_json()
    print(f"Total bookings: {len(total)}, total revenue: "
          f"Rs {sum(b['price'] for b in total)}")


if __name__ == "__main__":
    main()
