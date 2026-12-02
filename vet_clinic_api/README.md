# vet_clinic_api

A small Flask REST API for a vet clinic: owners and their pets,
appointments with a vet and a time slot, a double-booking check
(the same vet cannot have overlapping appointments on the same day —
returns `409`), appointment status, visit notes, and visit history per pet.

All data lives in memory — nothing is written to disk — and every response
is JSON.

## Endpoints

| Method | Path | Description |
| ------ | ---- | ----------- |
| POST | `/owners` | Add an owner: `{"name", "phone"}` |
| GET | `/owners` | List owners |
| GET | `/owners/<id>` | One owner with their pets |
| POST | `/pets` | Add a pet: `{"owner_id", "name", "species", "age"}` |
| GET | `/pets` | List pets |
| GET | `/pets/<id>` | One pet |
| POST | `/appointments` | Book: `{"pet_id", "vet", "date": "YYYY-MM-DD", "start_time": "HH:MM", "duration_min"?}` (default 30) |
| GET | `/appointments` | List appointments; optional `?date=` and `?vet=` filters |
| PATCH | `/appointments/<id>/status` | `{"status": "completed"}` or `"cancelled"` (from scheduled only) |
| POST | `/appointments/<id>/notes` | Add a visit note: `{"note"}` |
| GET | `/pets/<id>/visits` | Visit history for one pet, newest first |

Errors: `400` for bad input (bad date/time, negative age, bad status
change), `404` for a missing owner, pet or appointment, `409` when the
vet is already booked in an overlapping slot.

## How to run

```bash
python vet_clinic_api/demo.py
```

Or start the API yourself:

```python
from vet_clinic_api.app import create_app
app = create_app()
app.run(port=5000)
```

## Example output

```
Registered 2 owners.
Registered 2 pets:
  - Simba (cat, 3 yrs)
  - Bruno (dog, 5 yrs)

Booked appointment 1 for Simba with Dr. Sana at 10:00.
Double-booking attempt at 10:15 with Dr. Sana -> 409 {'error': "vet 'Dr. Sana' is already booked on 2026-12-03 from 10:00 for 30 minutes"}
Booked appointment 2 for Bruno with Dr. Sana at 11:00.

Simba's visit history:
  - 2026-12-03 10:00 with Dr. Sana: completed, notes: ['Annual vaccination given.']

Appointments on 2026-12-03: 2
```

## Tests

```bash
python -m pytest tests/test_vet_clinic_api.py -q
```

11 tests: owners/pets, appointment booking and validation, double-booking
`409` (including back-to-back slots and cancelled slots freeing up),
status flow, notes and visit history, and filtered listing.
