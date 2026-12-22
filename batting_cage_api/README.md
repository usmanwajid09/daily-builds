# batting_cage_api

Batting cage booking API (Flask, in-memory). Each cage offers a set of
pitch speeds (mph); bookings pick one of those speeds and can add
pitching-machine tokens and helmet rentals, with helmets limited by
stock across overlapping bookings.

## Endpoints

| Method | Path | Notes |
|---|---|---|
| POST | `/cages` | name (unique), price_per_hour, pitch_speeds (1-10 distinct, 30-100 mph) |
| GET | `/cages`, `/cages/<id>` | includes confirmed booking count |
| POST | `/bookings` | cage_id, customer, date, start_hour, duration_hours (1-4), pitch_speed (must be offered by the cage), optional tokens (0-100), helmet_rentals (0-6) |
| GET | `/bookings` | filter by `cage_id`, `date` |
| GET | `/bookings/<id>` | |
| POST | `/bookings/<id>/cancel` | frees the cage and helmets |
| GET | `/revenue`, `/summary` | total, rental revenue, by cage |

Stock: 12 helmets across overlapping bookings; tokens cost 1 each and
helmets 5 each on top of the cage fee.

Invalid input returns 400, unknown ids 404, and duplicate cages,
booking clashes, helmet over-stock and double-cancels 409.

## Demo

```bash
python batting_cage_api/demo.py
```

## Limitations

In-memory only (state resets on restart); whole-hour start times,
no payments or recurring bookings.

## Tests

```bash
python -m pytest tests/test_batting_cage_api.py -q
```
