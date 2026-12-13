# tea_house_api

Flask API for a tea house: tea menu, table bookings with time-slot clash
protection, and orders billed per booking. In-memory store.

## Endpoints

| Method | Path | Description |
|---|---|---|
| POST | `/teas` | Add tea `{name, price, kind?}` (409 on duplicate) |
| GET | `/teas` / `/teas/<id>` | List / fetch menu |
| POST | `/tables` | Add table `{number, seats}` (409 on duplicate number) |
| GET | `/tables` | List tables |
| POST | `/bookings` | Book `{table_id, customer_name, date, time_slot, party_size}` (409 on slot clash) |
| GET | `/bookings` / `/bookings/<id>` | List / fetch bookings (includes `bill_total`) |
| POST | `/bookings/<id>/orders` | Order teas `{items: [{tea_id, quantity}]}` |
| GET | `/bookings/<id>/bill` | Itemised bill with total |
| POST | `/bookings/<id>/complete` / `/cancel` | Finish or cancel (cancel frees the slot) |

Validation errors return `400 {"error": ...}`, unknown ids `404`.

## Example

```bash
curl -X POST localhost:5000/bookings -H 'Content-Type: application/json' \
  -d '{"table_id": 1, "customer_name": "Usman", "date": "2026-12-14", "time_slot": "17:00", "party_size": 3}'
curl -X POST localhost:5000/bookings/1/orders -H 'Content-Type: application/json' \
  -d '{"items": [{"tea_id": 1, "quantity": 3}]}'
curl localhost:5000/bookings/1/bill
```

Run the demo: `python tea_house_api/demo.py`.
