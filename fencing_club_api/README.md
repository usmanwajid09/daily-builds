# fencing_club_api

Fencing club booking API (Flask, in-memory). Pistes host bouts
(exactly 2 spots) and classes, each in one weapon; gear is rented
from stock per weapon.

## Endpoints

| Method | Path | Notes |
|---|---|---|
| POST | `/pistes` | name (unique), price_per_hour |
| GET | `/pistes`, `/pistes/<id>` | |
| POST | `/gear` | weapon, quantity — adds to stock |
| GET | `/gear` | stock by weapon |
| POST | `/sessions` | piste_id, title, kind (bout/class), weapon, date, start_hour, duration_hours (1-3), price, optional capacity |
| GET | `/sessions`, `/sessions/<id>` | filter by `weapon`, `kind`, `date`, `piste_id`; includes spots taken/left |
| POST | `/bookings` | session_id, fencer, optional spots, gear_rentals |
| GET | `/bookings`, `/bookings/<id>` | filter by `session_id` |
| POST | `/bookings/<id>/cancel` | frees spots and gear |
| GET | `/revenue`, `/summary` | total, gear revenue, by piste/weapon |

Weapons: foil, epee, sabre. Gear rental is 6 per set, checked
against stock for the session's weapon across overlapping sessions.

Invalid input returns 400, unknown ids 404, and duplicate pistes,
piste clashes, duplicate bookings, over-capacity, gear over-stock
and double-cancels 409.

## Demo

```bash
python fencing_club_api/demo.py
```

## Limitations

In-memory only (state resets on restart); whole-hour start times,
no payments or recurring sessions.

## Tests

```bash
python -m pytest tests/test_fencing_club_api.py -q
```
