# Scholarship Tracker API

A small in-memory Flask REST API for tracking scholarship applications
through a status pipeline: `saved` → `applied` → `interview` → `offer`
(or `rejected` at any point).

## Endpoints

| Method | Route | Description |
| ------ | ----- | ----------- |
| POST | `/scholarships` | Add one (`name`, `provider`, `amount`, `deadline`, `status`) |
| GET | `/scholarships` | List all, earliest deadline first (optional `?status=`) |
| GET | `/scholarships/<id>` | Get one scholarship |
| PATCH | `/scholarships/<id>/status` | Move it through the pipeline (`status`) |
| DELETE | `/scholarships/<id>` | Delete one |
| GET | `/summary` | Total count, counts by status, total value of offers |
| GET | `/upcoming?days=30` | Deadlines within the next N days, earliest first |

Bad status, negative amount, or bad deadline returns `400`; unknown ids
return `404`.

## Run the demo

```bash
python scholarship_tracker_api/demo.py
```

## Example output

```
Added #1: HEC Need-Based Scholarship (HEC Pakistan) — Rs 150000, deadline 2026-12-25, status applied
Added #2: MEXT Undergraduate Scholarship (Government of Japan) — Rs 2500000, deadline 2027-01-14, status saved
Added #3: DAAD Study Scholarship (DAAD Germany) — Rs 1800000, deadline 2026-12-10, status interview
Added #4: Commonwealth Scholarship (UK FCDO) — Rs 3000000, deadline 2026-12-10, status offer
Moved #2 'MEXT Undergraduate Scholarship' to status: applied
Total scholarships: 4
  applied: 2
  interview: 1
  offer: 1
  rejected: 0
  saved: 0
Total value of offers: Rs 3000000
Deadlines in the next 30 days: 3
  2026-12-10: DAAD Study Scholarship (interview)
  2026-12-10: Commonwealth Scholarship (offer)
  2026-12-25: HEC Need-Based Scholarship (applied)
```

## Tests

```bash
python -m pytest tests/test_scholarship_tracker_api.py -q
```

8 tests: creation, status/amount/deadline validation, full pipeline
transitions, invalid-status rejection, summary counts and offer value,
upcoming-deadline window and sorting, status filter, deletion + 404s.
