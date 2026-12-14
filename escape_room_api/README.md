# Escape Room API

A small Flask API for an escape-room venue: rooms with capacity,
difficulty and duration; bookings that occupy a room for its duration
with slot-clash prevention; team-size validation against capacity; and
completion times feeding a fastest-escape leaderboard. In-memory store;
no database.

## Endpoints

| Method | Path | Description |
|---|---|---|
| POST | `/rooms` | Add a room `{name, capacity, difficulty=medium, duration_minutes=60, price_per_person?}` (201; duplicate name 409) |
| GET | `/rooms?difficulty=hard` | List rooms, optionally by difficulty |
| GET | `/rooms/<id>` | One room |
| POST | `/bookings` | Book `{room_id, team_name, team_size, date, start_time}`; end = start + room duration; overlapping slot 409, team bigger than capacity 400 |
| GET | `/bookings?date=2026-12-20&room_id=1` | List bookings |
| GET | `/bookings/<id>` | One booking |
| POST | `/bookings/<id>/cancel` | Cancel a booking, freeing the slot |
| POST | `/bookings/<id>/complete` | Record the result `{escaped, completion_minutes}`; escaped teams must give a time within the room duration |
| GET | `/leaderboard?room_id=1&limit=5` | Fastest escapes, ranked |
| GET | `/rooms/<id>/leaderboard` | Fastest escapes for one room |
| GET | `/stats` | Rooms, bookings, escape rate, fastest time |

Difficulties: `easy`, `medium`, `hard`, `expert`. Times are `HH:MM`,
dates `YYYY-MM-DD`. Errors are JSON: `{"error": "..."}` with 400
(validation), 404 (missing) or 409 (conflict).

## Usage

```python
from escape_room_api.escape_room_api import create_app

client = create_app().test_client()
room = client.post("/rooms", json={"name": "Bank Heist", "capacity": 4}).get_json()
booking = client.post("/bookings", json={
    "room_id": room["id"], "team_name": "Overthinkers", "team_size": 4,
    "date": "2026-12-20", "start_time": "18:00"}).get_json()
client.post(f"/bookings/{booking['id']}/complete",
            json={"escaped": True, "completion_minutes": 42})
print(client.get("/leaderboard").get_json()[0]["team_name"])  # Overthinkers
```

## Run

```bash
python escape_room_api/demo.py
python -m pytest tests/test_escape_room_api.py -q
```
