# Food Truck API

A tiny REST food-truck API built with Flask. Menu, orders and the
location schedule live in an in-memory store, fresh on every start.

## Why

A food truck moves: it needs a menu that can sell out (unavailable items
can't be ordered), orders that flow pending → preparing → ready →
served, a dated location schedule with no overlapping slots, and daily
revenue counted from served orders only.

## Usage

```bash
pip install flask
python food_truck_api/demo.py
```

The demo adds a burger and fries, schedules Liberty Market on
2026-12-20, orders 2 burgers + 1 fries (total 1700), advances it to
served, and prints the day's revenue. Headline output:

```
Revenue 2026-12-20: 1700.0 from 1 served order(s)
```

To run for real: `flask --app "food_truck_api.app:create_app" run`

## API

| Method | Route | Description |
| ------ | ----- | ----------- |
| POST | `/menu` | `{"name", "price": >0, "category": optional, "available": optional}` (duplicate name → 409) |
| GET | `/menu` | List menu, optionally `?available=true/false` |
| GET | `/menu/<id>` | Fetch one item |
| POST | `/menu/<id>/availability` | `{"available": bool}` |
| POST | `/orders` | `{"customer_name", "date", "items": [{"item_id", "quantity"}]}` — unavailable item → 409 |
| GET | `/orders` | List orders, optionally `?date=` and/or `?status=` |
| GET | `/orders/<id>` | Fetch one order |
| POST | `/orders/<id>/advance` | pending → preparing → ready → served |
| POST | `/orders/<id>/cancel` | Cancel a pending/preparing order |
| POST | `/locations` | `{"date", "location", "start_time", "end_time"}` — overlapping slot → 409 |
| GET | `/locations` | List schedule, optionally `?date=` |
| GET | `/revenue?date=YYYY-MM-DD` | Served-order revenue for that date |

Validation errors return `400` with `{"error": "..."}`; unknown ids
`404`; duplicates, unavailable items, slot overlaps and illegal status
changes `409`.

## Run tests

```bash
python -m pytest tests/test_food_truck_api.py -v
```
