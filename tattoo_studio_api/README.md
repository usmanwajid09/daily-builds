# Tattoo Studio API

A tiny REST tattoo-studio API built with Flask. Artists and appointments
live in an in-memory store (fresh on every app start).

## Why

A studio sells an artist's hours: an appointment reserves a time interval
for one artist (overlaps clash, 409), the price is
`hourly_rate * duration_hours`, deposits pay it down, completing requires
the balance settled in full, and cancelling forfeits the deposit and
frees the slot for someone else.

## Usage

```bash
pip install flask
python tattoo_studio_api/demo.py
```

The demo adds a blackwork artist at 6000/hour, books a 2-hour session
(total 12000, deposit 4000), shows an overlapping booking rejected 409,
pays the balance and completes. Headline output:

```
Appointment 1: total 12000, deposit 4000, balance 8000
```

To run for real: `flask --app "tattoo_studio_api.tattoo_studio_api:create_app" run`

## API

| Method | Route | Description |
| ------ | ----- | ----------- |
| POST | `/artists` | Create: `{"name", "style", "hourly_rate": >0}` (duplicate name → 409) |
| GET | `/artists` / `/artists/<id>` | List / fetch artists |
| POST | `/appointments` | `{"customer_name", "artist_id", "date", "start_time", "duration_hours": (0,8], "design"?, "deposit"?}` — overlap for same artist → 409 |
| GET | `/appointments` / `/appointments/<id>` | List (optional `?status=`, `?date=`, `?artist_id=`) / fetch, with `balance_due` |
| POST | `/appointments/<id>/deposit` | `{"amount": >0}` pays down the balance; overpaying → 409 |
| POST | `/appointments/<id>/complete` | Booked → completed; unpaid balance → 409 |
| POST | `/appointments/<id>/cancel` | Booked → cancelled, deposit forfeited, slot freed |
| GET | `/revenue` | Completed count, total revenue, forfeited deposits |

Validation errors return `400` with `{"error": "..."}`; unknown ids
`404`; duplicates, clashes and illegal status changes `409`.

## Run tests

```bash
python -m pytest tests/test_tattoo_studio_api.py -v
```
