# Moving Company API

A small Flask API for a moving company: truck sizes with distance +
volume pricing, crew fees, a finite fleet per day, and 25% deposits.

## Pricing rules

Price = base + `distance_km` × per-km + `volume_m3` × per-m³ + crew fee.
Two movers are included; each extra crew member (max crew 6) adds $40.

| Truck | Base | Per km | Per m³ | Trucks/day |
| --- | --- | --- | --- | --- |
| small | $200 | $1.50 | $8 | 3 |
| medium | $350 | $2.00 | $10 | 2 |
| large | $550 | $2.80 | $12 | 1 |

Deposit due at booking: 25% of the price.

## Endpoints

| Method | Path | Description |
| --- | --- | --- |
| GET | `/health` | Health check |
| GET | `/trucks` | Truck pricing + fleet sizes |
| POST | `/bookings` | Create booking (`customer`, `truck_size`, `date`, `distance_km`, `volume_m3`, optional `crew_size`) |
| GET | `/bookings?date=` | List bookings, optionally by date |
| GET | `/bookings/<id>` | One booking |
| GET | `/availability?date=` | Remaining trucks per size for a date |
| POST | `/bookings/<id>/complete` | Mark a booked move completed |
| POST | `/bookings/<id>/cancel` | Cancel (frees the truck that day) |
| GET | `/summary` | Counts, booked value, deposits, revenue |

Errors: `400` validation, `404` unknown booking, `409` no trucks left
that day or bad state transition.

## Run

```bash
cd ~/workspace/daily-builds
~/workspace/db-venv/bin/python -m moving_company_api.demo
~/workspace/db-venv/bin/python -m pytest tests/test_moving_company_api.py -q
```
