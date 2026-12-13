"""Demo: menu, table booking, slot clash, orders and the bill.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tea_house_api import create_app


def main():
    client = create_app().test_client()
    doodh = client.post("/teas", json={"name": "Doodh Patti", "price": 250}).get_json()
    green = client.post("/teas", json={"name": "Green Tea", "price": 200,
                                       "kind": "green"}).get_json()
    table = client.post("/tables", json={"number": 4, "seats": 4}).get_json()
    print(f"Menu: {doodh['name']} {doodh['price']}, {green['name']} {green['price']}; "
          f"table {table['number']} seats {table['seats']}")
    booking = client.post("/bookings", json={
        "table_id": table["id"], "customer_name": "Usman Wajid", "date": "2026-12-14",
        "time_slot": "17:00", "party_size": 3}).get_json()
    print(f"Booking {booking['id']}: table {table['number']} on {booking['date']} "
          f"at {booking['time_slot']} for {booking['party_size']}")
    clash = client.post("/bookings", json={
        "table_id": table["id"], "customer_name": "Hamza", "date": "2026-12-14",
        "time_slot": "17:00", "party_size": 2})
    print(f"Double-booking same slot -> {clash.status_code}: {clash.get_json()['error']}")
    client.post(f"/bookings/{booking['id']}/orders", json={"items": [
        {"tea_id": doodh["id"], "quantity": 3}, {"tea_id": green["id"], "quantity": 1}]})
    bill = client.get(f"/bookings/{booking['id']}/bill").get_json()
    print(f"Bill lines: {[(line['name'], line['quantity'], line['line_total']) for line in bill['lines']]}")
    print(f"Bill total: {bill['total']}")
    done = client.post(f"/bookings/{booking['id']}/complete").get_json()
    print(f"Booking after complete: {done['status']}")


if __name__ == "__main__":
    main()
