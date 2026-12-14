"""Demo: stock the game library, book a table, check out a game, bill
the session per person-hour.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from board_game_cafe_api.board_game_cafe_api import create_app


def main():
    client = create_app().test_client()
    catan = client.post("/games", json={"title": "Catan", "min_players": 3,
                                        "max_players": 4, "copies": 2}).get_json()
    client.post("/games", json={"title": "Chess", "min_players": 2,
                                "max_players": 2, "copies": 3})
    table = client.post("/tables", json={"name": "Window 1", "seats": 4}).get_json()
    print(f"Games for 4 players: "
          f"{[g['title'] for g in client.get('/games?players=4').get_json()]}")
    booking = client.post("/bookings", json={
        "table_id": table["id"], "customer_name": "Usman Wajid",
        "party_size": 4, "date": "2026-12-20",
        "start_time": "18:00", "end_time": "20:30"}).get_json()
    print(f"Booking {booking['id']}: {booking['date']} "
          f"{booking['start_time']}-{booking['end_time']}, party of {booking['party_size']}")
    clash = client.post("/bookings", json={
        "table_id": table["id"], "customer_name": "Hamza", "party_size": 2,
        "date": "2026-12-20", "start_time": "19:00", "end_time": "21:00"})
    print(f"Overlapping booking -> {clash.status_code}: {clash.get_json()['error']}")
    checkout = client.post("/checkouts", json={"booking_id": booking["id"],
                                               "game_id": catan["id"]}).get_json()
    print(f"Checked out {checkout['game_title']} to booking {checkout['booking_id']}")
    bill = client.post(f"/bookings/{booking['id']}/bill",
                       json={"hours_played": 2.5}).get_json()
    print(f"Bill: {bill['party_size']} people x {bill['hours_played']}h x "
          f"{bill['rate_per_person_hour']} = {bill['total']}")


if __name__ == "__main__":
    main()
