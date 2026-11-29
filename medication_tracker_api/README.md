# medication_tracker_api

Medication tracker API: medications with dosage and schedule, dose logging,
adherence percentages and a missed-dose list. Flask + stdlib only,
in-memory storage (fresh on every `create_app()` call).

## Endpoints

| Method | Path | Description |
| --- | --- | --- |
| POST | `/medications` | Add a medication `{"name", "dosage", "frequency_per_day", "times"?}` — if `times` is given it must list exactly `frequency_per_day` valid HH:MM times |
| GET | `/medications` | List medications |
| GET | `/medications/<id>` | Fetch one medication — 404 if unknown |
| PUT | `/medications/<id>` | Update name / dosage / frequency / times |
| DELETE | `/medications/<id>` | Delete a medication and its dose log |
| POST | `/medications/<id>/doses` | Log a dose `{"date"?, "time"?, "taken"?}` — defaults today, now, taken=true |
| GET | `/medications/<id>/doses` | List logged doses; `?date=` filter |
| GET | `/medications/<id>/adherence` | Adherence over `?start=&end=` (default last 7 days): expected, taken, missed, adherence % |
| GET | `/missed` | Missed doses over the last `?days=` days (default 7) |
| GET | `/stats` | Medication count, doses logged, 7-day adherence % |

## How to run

```bash
python medication_tracker_api/demo.py
python -m pytest tests/test_medication_tracker_api.py -q
```

## Example output

```
Added medication #1: Metformin 500mg, 2x/day at 08:00, 20:00
Added medication #2: Vitamin D 1000 IU, 1x/day
Logged dose #1 for Metformin at 08:00 (taken=True)
Logged dose #2 for Metformin at 20:00 (taken=True)
Adherence for Metformin today: 2/2 doses = 100.0%
Adherence for Vitamin D today: 0/1 doses = 0.0% (no dose logged yet)
Missed doses today: 1 entry — Vitamin D missing 1 dose
Stats: 2 medications, 2 doses logged, 7-day adherence 9.5%
```

13 tests, all passing.
