# ice_rink_api

Ice rink booking API (Flask, in-memory). Public sessions have a
capacity; skates are rented by size from stock; private ice
bookings may not overlap sessions or other private bookings.

## Endpoints

| Method | Path | Notes |
|---|---|---|
| POST | `/sessions` | title, date, start_hour, duration_hours (1-4), capacity (1-200), price |
| GET | `/sessions`, `/sessions/<id>` | includes `spots_taken` / `spots_left` |
| POST | `/skates` | size (28-47), quantity — adds to stock |
| GET | `/skates` | stock by size |
| POST | `/bookings` | session_id, skater, optional spots, skate_rentals + skate_size |
| GET | `/bookings`, `/bookings/<id>` | filter by `session_id` |
| POST | `/bookings/<id>/cancel` | frees spots and skates |
| POST | `/private-bookings` | name, date, start_hour, duration_hours, price_per_hour, optional guests |
| GET | `/private-bookings` | |
| POST | `/private-bookings/<id>/cancel` | |
| GET | `/revenue`, `/summary` | total, skate/private revenue, by session |

Skate rental is 5 per pair, checked against stock for the size
across overlapping sessions.

Invalid input returns 400, unknown ids 404, and clashes, duplicate
bookings, over-capacity, skate over-stock and double-cancels 409.

## Demo

```bash
python ice_rink_api/demo.py
```

## Limitations

In-memory only (state resets on restart); one rink, whole-hour
start times, no payments or recurring sessions.

## Tests

```bash
python -m pytest tests/test_ice_rink_api.py -q
```
