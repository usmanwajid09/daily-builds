# Board Game Cafe API

A small Flask API for a board game cafe: a game library with player
counts and copy counts, tables booked for date/time slots with overlap
protection, games checked out to a table, and session billing per
person-hour. In-memory store; no database.

## Endpoints

| Method | Path | Description |
|---|---|---|
| POST | `/games` | Add a game `{title, min_players, max_players, copies=1}` (201; duplicate title 409) |
| GET | `/games?players=4` | List games, optionally only those fitting a party size |
| GET | `/games/<id>` | One game, including `copies_available` |
| POST | `/tables` | Add a table `{name, seats}` (201; duplicate name 409) |
| GET | `/tables` | List tables |
| POST | `/bookings` | Book `{table_id, customer_name, party_size, date, start_time, end_time}`; overlapping slot on the same table 409, party bigger than seats 400 |
| GET | `/bookings?date=2026-12-20&table_id=1` | List bookings |
| GET | `/bookings/<id>` | One booking |
| POST | `/bookings/<id>/cancel` | Cancel a booking, freeing the slot |
| POST | `/checkouts` | Check a game out `{booking_id, game_id}`; no copies left or already out to this table 409, party outside player range 400 |
| GET | `/checkouts?status=checked_out` | List checkouts |
| POST | `/checkouts/<id>/return` | Return a game (repeat 409) |
| POST | `/bookings/<id>/bill` | Bill the session `{hours_played, rate_per_person_hour=300}`; total = party × hours × rate, marks booking completed |

Times are `HH:MM`, dates `YYYY-MM-DD`. Back-to-back bookings (one ends
exactly when the next starts) do not clash. Errors are JSON:
`{"error": "..."}` with 400 (validation), 404 (missing) or 409 (conflict).

## Usage

```python
from board_game_cafe_api.board_game_cafe_api import create_app

client = create_app().test_client()
table = client.post("/tables", json={"name": "Window 1", "seats": 4}).get_json()
booking = client.post("/bookings", json={
    "table_id": table["id"], "customer_name": "Usman", "party_size": 4,
    "date": "2026-12-20", "start_time": "18:00", "end_time": "20:00"}).get_json()
print(client.post(f"/bookings/{booking['id']}/bill", json={}).get_json()["total"])  # 2400
```

## Run

```bash
python board_game_cafe_api/demo.py
python -m pytest tests/test_board_game_cafe_api.py -q
```
