# Florist API

A tiny REST florist API built with Flask. Bouquets, delivery slots and
orders live in an in-memory store (fresh on every app start).

## Why

A florist is perishable stock plus a delivery van with limited room:
placing an order must check and decrement bouquet stock (never oversell),
reserve a place in a delivery slot (never overbook the van), total the
bill, move through pending → arranging → out_for_delivery → delivered,
and restore stock and the slot place on cancellation.

## Usage

```bash
pip install flask
python florist_api/demo.py
```

The demo stocks red roses, opens a delivery slot, orders 2 bouquets
(total 7000), tries to oversell (rejected 409), delivers the order and
reports revenue. Headline output:

```
Order 1 total: 7000 (status pending)
```

To run for real: `flask --app "florist_api.florist_api:create_app" run`

## API

| Method | Route | Description |
| ------ | ----- | ----------- |
| POST | `/bouquets` | Create: `{"name", "price": >0, "stock": int >=0}` (duplicate name → 409) |
| GET | `/bouquets` / `/bouquets/<id>` | List / fetch bouquets |
| POST | `/bouquets/<id>/restock` | `{"quantity": int >0}` adds stock |
| POST | `/delivery-slots` | `{"date": "YYYY-MM-DD", "time": "HH:MM", "capacity": int >0}` (same date+time → 409) |
| GET | `/delivery-slots` / `/delivery-slots/<id>` | List / fetch, with `booked` and `places_left` |
| POST | `/orders` | `{"customer_name", "bouquet_id", "quantity", "delivery_slot_id"?}` — decrements stock, reserves slot; oversell or full slot → 409 |
| GET | `/orders` / `/orders/<id>` | List (optional `?status=X`) / fetch orders |
| POST | `/orders/<id>/advance` | pending → arranging → out_for_delivery → delivered |
| POST | `/orders/<id>/cancel` | Cancel pending/arranging order, restores stock and slot place |
| GET | `/revenue` | Delivered order count and total revenue |

Validation errors return `400` with `{"error": "..."}`; unknown ids
`404`; duplicates, overselling, full slots and illegal status changes `409`.

## Run tests

```bash
python -m pytest tests/test_florist_api.py -v
```
