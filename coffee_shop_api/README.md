# coffee_shop_api

A small Flask REST API for a coffee shop: a menu with per-size prices,
orders with size and quantity, an order status flow
(placed -> preparing -> ready -> picked_up, or cancelled from
placed/preparing), and daily revenue from picked-up orders.

All data lives in memory — nothing is written to disk — and every response
is JSON.

## Endpoints

| Method | Path | Description |
| ------ | ---- | ----------- |
| POST | `/menu` | Add a menu item: `{"name", "prices": {"small"/"medium"/"large": number}}` |
| GET | `/menu` | List menu items |
| GET | `/menu/<id>` | One menu item |
| POST | `/orders` | Place an order: `{"item_id", "size", "quantity"}` |
| GET | `/orders` | List orders (optional `?status=` filter) |
| GET | `/orders/<id>` | One order |
| PATCH | `/orders/<id>/status` | Advance the status: `{"status"}` |
| GET | `/revenue` | Revenue from picked-up orders; optional `?date=YYYY-MM-DD` (default today) |

Errors: `400` for bad input (unknown size, bad quantity, skipping a status
step, cancelling a ready/picked-up order), `404` for a missing menu item
or order.

## How to run

```bash
python coffee_shop_api/demo.py
```

Or start the API yourself:

```python
from coffee_shop_api.app import create_app
app = create_app()
app.run(port=5000)
```

## Example output

```
Menu has 3 items:
  - Espresso: {'large': 450, 'medium': 350, 'small': 250}
  - Cappuccino: {'large': 500, 'medium': 400, 'small': 300}
  - Latte: {'large': 550, 'medium': 450, 'small': 350}

Placed 3 orders:
  - order 1: 2x medium Espresso = 700 (placed)
  - order 2: 1x large Cappuccino = 500 (placed)
  - order 3: 3x small Latte = 1050 (placed)

Order statuses after updates:
  - order 1: Espresso (medium) -> picked_up
  - order 2: Cappuccino (large) -> ready
  - order 3: Latte (small) -> placed

Revenue for 2026-12-02: 700 from 1 picked-up order(s).
```

## Tests

```bash
python -m pytest tests/test_coffee_shop_api.py -q
```

11 tests: menu creation and validation, order totals, status flow
(including skipping steps and illegal cancels), status filtering,
revenue (only picked-up orders count), and 404s.
