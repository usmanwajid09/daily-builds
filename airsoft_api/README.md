# airsoft_api

Airsoft field booking API (Flask, in-memory). Fields have a player
capacity and rental gun/mask stock; overlapping sessions on one field
share that capacity and stock, so a session is rejected when it would
push the field over capacity or run out of rentals.

## Endpoints

| Method | Path | Notes |
|---|---|---|
| POST | `/fields` | name (unique), capacity (2-200), price_per_player, optional gun_stock / mask_stock (default 20) |
| GET | `/fields`, `/fields/<id>` | includes confirmed session count |
| POST | `/sessions` | field_id, players (2-100 distinct names), date, start_hour, duration_hours (1-8), optional rental_guns / rental_masks (0 to player count) |
| GET | `/sessions` | filter by `field_id`, `date` |
| GET | `/sessions/<id>` | |
| POST | `/sessions/<id>/cancel` | frees capacity and rentals |
| GET | `/revenue`, `/summary` | total, rental revenue, player count, by field |

Rental guns cost 15 and masks 5 on top of the per-player field fee.
A player cannot be in two overlapping sessions on the same field.

Invalid input returns 400, unknown ids 404, and duplicate fields,
over-capacity, rental over-stock, double-booked players and
double-cancels 409.

## Demo

```bash
python airsoft_api/demo.py
```

## Limitations

In-memory only (state resets on restart); whole-hour start times,
flat per-player fee regardless of duration, no payments or teams.

## Tests

```bash
python -m pytest tests/test_airsoft_api.py -q
```
