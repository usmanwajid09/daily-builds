# Bakery API

A tiny REST bakery API built with Flask. Items and orders live in an
in-memory store (fresh on every app start), ideal for learning REST
patterns and testing with Flask's test client.

## Why

A bakery counter is stock plus orders: placing an order must check and
decrement stock atomically (never oversell), total the bill, move through
pending → baking → ready → delivered, restore stock on cancellation, and
flag items running low before they sell out.

## Usage

```bash
pip install flask
python bakery_api/demo.py
```

The demo stocks croissants and chocolate cake, orders 4 croissants + 1
cake (total 3900), tries to oversell the cake (rejected 409), advances the
order to delivered, and lists low-stock items. Headline output:

```
Order 1 total: 3900.0 (status pending)
```

To run for real: `flask --app "bakery_api.app:create_app" run`

## API

| Method | Route | Description |
| ------ | ----- | ----------- |
| POST | `/items` | Create item: `{"name", "price": >0, "stock": int >=0}` (duplicate name → 409) |
| GET | `/items` | List items |
| GET | `/items/low-stock?threshold=5` | Items with stock ≤ threshold, lowest first |
| GET | `/items/<id>` | Fetch one item |
| POST | `/items/<id>/restock` | `{"quantity": int >0}` adds stock |
| POST | `/orders` | `{"customer_name", "items": [{"item_id", "quantity"}]}` — decrements stock, computes total; insufficient stock → 409 |
| GET | `/orders` | List orders, optionally `?status=X` |
| GET | `/orders/<id>` | Fetch one order |
| POST | `/orders/<id>/advance` | pending → baking → ready → delivered |
| POST | `/orders/<id>/cancel` | Cancel pending/baking order, restores stock |

Validation errors return `400` with `{"error": "..."}`; unknown ids
`404`; duplicate names, overselling and illegal status changes `409`.

## Run tests

```bash
python -m pytest tests/test_bakery_api.py -v
```
