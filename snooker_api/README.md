# snooker_api

Snooker club booking API (Flask, in-memory). Tables are booked by
2-4 players with optional cue rentals (limited by stock across
overlapping bookings), and frame scores with breaks are recorded
against a booking as the match progresses.

## Endpoints

| Method | Path | Notes |
|---|---|---|
| POST | `/tables` | name (unique), price_per_hour |
| GET | `/tables`, `/tables/<id>` | includes confirmed booking count |
| POST | `/bookings` | table_id, players (2-4 distinct names), date, start_hour, duration_hours (1-6), optional cue_rentals (0 to player count) |
| GET | `/bookings` | filter by `table_id`, `date`; includes frames and frame_wins |
| GET | `/bookings/<id>` | |
| POST | `/bookings/<id>/cancel` | frees the table and cues |
| POST | `/bookings/<id>/frames` | scores (one per player, 0-200), optional breaks [{player, points 1-147}] |
| GET | `/bookings/<id>/frames` | frames plus running frame_wins |
| GET | `/revenue`, `/summary` | total, rental revenue, frames played, by table |

A break cannot exceed 147 or the player's own frame score; a tied
frame has no winner. Cue rentals cost 4 each; stock is 16 cues across
overlapping bookings.

Invalid input returns 400, unknown ids 404, and duplicate tables,
booking clashes, cue over-stock, frames on cancelled bookings and
double-cancels 409.

## Demo

```bash
python snooker_api/demo.py
```

## Limitations

In-memory only (state resets on restart); whole-hour start times,
no ball-by-ball scoring, payments or recurring bookings.

## Tests

```bash
python -m pytest tests/test_snooker_api.py -q
```
