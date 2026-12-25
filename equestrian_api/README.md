# equestrian_api

Flask stable API: horses with a maximum rider weight and a minimum
rider level, lesson bookings checked for horse/rider suitability and
arena (or horse) time clashes, and a revenue summary.

## Endpoints

| Method | Path | Notes |
| --- | --- | --- |
| POST | `/horses` | `{name, breed?, age_years, max_rider_weight_kg, level?, price_per_hour?}` → 201; duplicate name 409 |
| GET | `/horses`, `/horses/<id>` | list / one horse |
| POST | `/lessons` | `{rider_name, rider_weight_kg, rider_level?, horse_id, arena, date, start_time, duration_minutes?}` → 201, price pro-rated from the horse's hourly rate |
| GET | `/lessons`, `/lessons/<id>` | list / one lesson |
| POST | `/lessons/<id>/cancel` | frees the slot; cancelling twice → 409 |
| GET | `/summary` | horses, confirmed/cancelled lessons, minutes, revenue |

`level` is the minimum rider level a horse suits (`beginner` <
`intermediate` < `advanced`). A rider over the horse's weight limit,
below its level, or overlapping another confirmed lesson in the same
arena (or on the same horse) on the same date returns `409`.
Validation failures return `400 {"error": ...}` and unknown
horses/lessons/routes return JSON `404`. Back-to-back lessons
(one ending exactly when the next starts) do not clash.

## Demo

```bash
python equestrian_api/demo.py
```

## Tests

```bash
python -m pytest tests/test_equestrian_api.py -q
```
