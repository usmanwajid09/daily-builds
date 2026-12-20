# martial_arts_api

Martial arts dojo booking API (Flask, in-memory). One mat, so
classes on the same date may not overlap; each class has a minimum
belt level students must meet.

## Endpoints

| Method | Path | Notes |
|---|---|---|
| POST | `/classes` | title, instructor, discipline, date, start_hour, duration_hours (1-4), capacity (1-40), price, optional min_belt |
| GET | `/classes` | filter by `instructor`, `discipline`, `date`, `min_belt` |
| GET | `/classes/<id>` | includes `spots_taken` / `spots_left` |
| POST | `/bookings` | class_id, student, optional spots, belt |
| GET | `/bookings` | filter by `class_id` |
| GET | `/bookings/<id>` | |
| POST | `/bookings/<id>/cancel` | frees the spots |
| GET | `/revenue`, `/summary` | total, spots sold, by class/discipline |

Disciplines: karate, taekwondo, judo, bjj, muay_thai, kung_fu,
aikido, boxing. Belts in order: white, yellow, orange, green,
blue, brown, black.

Invalid input returns 400, unknown ids 404, and mat clashes,
duplicate bookings, over-capacity and double-cancels 409. A student
below the class minimum belt is rejected with 400.

## Demo

```bash
python martial_arts_api/demo.py
```

## Limitations

In-memory only (state resets on restart); one mat, whole-hour
start times, no payments or recurring classes.

## Tests

```bash
python -m pytest tests/test_martial_arts_api.py -q
```
