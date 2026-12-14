"""Demo: create rooms, book teams into slots, record escapes, and read
the fastest-escape leaderboard.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from escape_room_api.escape_room_api import create_app


def main():
    client = create_app().test_client()
    tomb = client.post("/rooms", json={
        "name": "Pharaoh's Tomb", "capacity": 6, "difficulty": "hard",
        "duration_minutes": 60, "price_per_person": 1500}).get_json()
    client.post("/rooms", json={"name": "Bank Heist", "capacity": 4,
                                "difficulty": "medium"})
    print(f"Hard rooms: {[r['name'] for r in client.get('/rooms?difficulty=hard').get_json()]}")
    teams = [("Overthinkers", 5, "18:00", True, 47),
             ("Code Breakers", 4, "19:30", True, 38),
             ("Last Minute", 6, "21:00", False, None)]
    for name, size, start, escaped, minutes in teams:
        booking = client.post("/bookings", json={
            "room_id": tomb["id"], "team_name": name, "team_size": size,
            "date": "2026-12-20", "start_time": start}).get_json()
        payload = {"escaped": escaped}
        if minutes:
            payload["completion_minutes"] = minutes
        done = client.post(f"/bookings/{booking['id']}/complete",
                           json=payload).get_json()
        print(f"{name}: {done['start_time']}-{done['end_time']}, "
              f"escaped={done['escaped']} in {done['completion_minutes']} min, "
              f"total {done['total_price']}")
    clash = client.post("/bookings", json={
        "room_id": tomb["id"], "team_name": "Clashers", "team_size": 3,
        "date": "2026-12-20", "start_time": "18:30"})
    print(f"Clashing slot -> {clash.status_code}: {clash.get_json()['error']}")
    board = client.get("/leaderboard").get_json()
    print(f"Leaderboard: {[(e['rank'], e['team_name'], e['completion_minutes']) for e in board]}")
    print(f"Stats: {client.get('/stats').get_json()}")


if __name__ == "__main__":
    main()
