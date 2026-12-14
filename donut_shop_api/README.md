# donut_shop_api

Flask API for a donut shop: batch stock per donut type, dozen pricing
(every full dozen charged as 10), pre-orders with pickup-slot capacity
(60 donuts per slot), and a revenue summary. In-memory store.

## Endpoints

| Method | Path | Description |
|---|---|---|
| POST | `/donuts` | Add type `{name, price, stock}` (409 on duplicate) |
| GET | `/donuts` / `/donuts/<id>` | List / fetch types |
| POST | `/donuts/<id>/restock` | Add a batch `{quantity}` |
| POST | `/orders` | Walk-in order `{customer_name, items: [{donut_id, quantity}]}` (409 if oversold) |
| GET | `/orders` | List walk-in orders |
| POST | `/preorders` | Pre-order `{customer_name, pickup_date, pickup_slot, items}` (409 if slot full) |
| GET | `/preorders` / `/preorders/<id>` | List / fetch pre-orders |
| POST | `/preorders/<id>/complete` / `/cancel` | Picked up, or cancel (releases stock + slot) |
| GET | `/summary` | Donuts sold, dozen discount given, revenue |

Validation errors return `400 {"error": ...}`, unknown ids `404`.

## Example

```bash
curl -X POST localhost:5000/preorders -H 'Content-Type: application/json' \
  -d '{"customer_name": "Usman", "pickup_date": "2026-12-14", "pickup_slot": "09:00", "items": [{"donut_id": 1, "quantity": 24}]}'
# 24 glazed @150 -> charged as 20 -> total 3000, dozen_discount 600
curl localhost:5000/summary
```

Run the demo: `python donut_shop_api/demo.py`.
