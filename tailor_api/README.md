# Tailor API

A tiny REST tailor API built with Flask. Customers (with measurements)
and stitching orders live in an in-memory store, fresh on every start.

## Why

Tailoring runs on measurements and due dates: store each customer's
measurements once, price work by garment type, track an order through
received → cutting → stitching → ready → delivered, and surface overdue
orders before customers come asking.

## Usage

```bash
pip install flask
python tailor_api/demo.py
```

The demo saves a customer's chest/waist/sleeve measurements, orders two
shalwar kameez (total 5000) due 2026-12-20, advances it to ready, then
shows a shirt order as overdue as of 2026-12-15. Headline output:

```
Order 1: 2x shalwar_kameez total 5000 due 2026-12-20 (received)
```

To run for real: `flask --app "tailor_api.app:create_app" run`

## API

| Method | Route | Description |
| ------ | ----- | ----------- |
| GET | `/prices` | Price by garment type (shirt, trouser, shalwar_kameez, waistcoat, dress, suit) |
| POST | `/customers` | `{"name", "measurements": {"chest": 40, ...}, "phone": optional}` |
| GET | `/customers` / `/customers/<id>` | List / fetch customers |
| POST | `/customers/<id>/measurements` | Merge updated measurements |
| POST | `/orders` | `{"customer_id", "garment_type", "due_date": "YYYY-MM-DD", "quantity": optional}` — total = garment price × quantity |
| GET | `/orders` | List orders, optionally `?status=X` and/or `?customer_id=<id>` |
| GET | `/orders/overdue?as_of=YYYY-MM-DD` | Undelivered orders due before `as_of` |
| GET | `/orders/<id>` | Fetch one order |
| POST | `/orders/<id>/advance` | received → cutting → stitching → ready → delivered |
| POST | `/orders/<id>/cancel` | Cancel a received/cutting order |

Validation errors return `400` with `{"error": "..."}`; unknown ids
`404`; illegal status changes `409`.

## Run tests

```bash
python -m pytest tests/test_tailor_api.py -v
```
