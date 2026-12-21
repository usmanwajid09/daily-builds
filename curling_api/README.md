# curling_api

Curling club booking API (Flask, in-memory). Sheets are booked for
games between two teams of four players over 1-10 ends; stone and
broom rentals are limited by stock during overlapping games.

## Endpoints

| Method | Path | Notes |
|---|---|---|
| POST | `/sheets` | name (unique), price_per_hour |
| GET | `/sheets`, `/sheets/<id>` | includes confirmed game count |
| POST | `/games` | sheet_id, team_a/team_b, players_a/players_b (4 each), date, start_hour, duration_hours (1-4), optional ends (default 8), stone_rentals (0-16), broom_rentals (0-8) |
| GET | `/games` | filter by `sheet_id`, `date` |
| GET | `/games/<id>` | |
| POST | `/games/<id>/cancel` | frees the sheet and rentals |
| GET | `/revenue`, `/summary` | total, rental revenue, by sheet |

Stock: 32 stones and 16 brooms across overlapping games; rentals
cost 2 per stone and 3 per broom on top of the sheet fee.

Invalid input returns 400, unknown ids 404, and duplicate sheets,
sheet clashes, rental over-stock and double-cancels 409.

## Demo

```bash
python curling_api/demo.py
```

## Limitations

In-memory only (state resets on restart); whole-hour start times,
no scoring, payments or recurring games.

## Tests

```bash
python -m pytest tests/test_curling_api.py -q
```
