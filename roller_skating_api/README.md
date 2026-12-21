# roller_skating_api

Roller skating rink booking API (Flask, in-memory). Sessions have
a capacity shared by ordinary bookings and party guests; skates
are rented by size from stock.

## Endpoints

| Method | Path | Notes |
|---|---|---|
| POST | `/sessions` | title, date, start_hour, duration_hours (1-4), capacity (1-150), price, optional party_price_per_guest |
| GET | `/sessions`, `/sessions/<id>` | includes `spots_taken` / `spots_left` |
| POST | `/skates` | size (28-47), quantity — adds to stock |
| GET | `/skates` | stock by size |
| POST | `/bookings` | session_id, skater, optional spots, skate_rentals + skate_size |
| GET | `/bookings`, `/bookings/<id>` | filter by `session_id` |
| POST | `/bookings/<id>/cancel` | frees spots and skates |
| POST | `/parties` | session_id, host, guests (2-60), optional skate_rentals + skate_size |
| GET | `/parties`, `/parties/<id>` | filter by `session_id` |
| POST | `/parties/<id>/cancel` | frees the guest spots |
| GET | `/revenue`, `/summary` | total, party/skate revenue, by session |

Skate rental is 4 per pair, checked against stock for the size
across overlapping sessions. Party guests count toward capacity.

Invalid input returns 400, unknown ids 404, and duplicate
bookings/parties, over-capacity, skate over-stock and
double-cancels 409.

## Demo

```bash
python roller_skating_api/demo.py
```

## Limitations

In-memory only (state resets on restart); whole-hour start times,
no payments or recurring sessions.

## Tests

```bash
python -m pytest tests/test_roller_skating_api.py -q
```
