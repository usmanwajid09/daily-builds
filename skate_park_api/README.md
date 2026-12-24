# skate_park_api

Flask API for a skate park: **ramps** host dated **sessions** with a
skater capacity, ticket price and a rental **helmet stock**;
**bookings** reserve spots (and helmets) for a party. Capacity and
helmet limits are checked in full before anything is reserved, so an
over-capacity booking gets `409` and leaves the session untouched.
Cancelling a booking frees its spots and helmets. In-memory store,
fresh per `create_app()`.

## Endpoints

| Method | Path | Notes |
|---|---|---|
| POST | `/ramps` | `{name, difficulty?, capacity}` — duplicate name `409` |
| GET | `/ramps`, `/ramps/<id>` | list / one ramp (`404`) |
| POST | `/sessions` | `{ramp_id, date, start_time, duration_hours?, capacity?, price_per_skater, helmet_stock?, helmet_price?}` — same ramp+date+time `409`, capacity above the ramp's `400` |
| GET | `/sessions`, `/sessions/<id>` | includes `booked`, `spots_left`, `helmets_left` |
| POST | `/bookings` | `{session_id, customer, skaters, helmets?}` — full session or helmet shortage `409`, helmets > skaters `400` |
| GET | `/bookings`, `/bookings/<id>` | list / one booking |
| POST | `/bookings/<id>/cancel` | frees spots + helmets; double-cancel `409` |
| GET | `/revenue` (alias `/summary`) | confirmed bookings, skaters, helmets rented, ticket/helmet/total revenue |

Invalid fields return `400` with an `error` message; unknown ids and
routes return `404`.

## Demo

```bash
python skate_park_api/demo.py
```

## Tests

```bash
python -m pytest tests/test_skate_park_api.py -q
```
