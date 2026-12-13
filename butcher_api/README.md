# butcher_api

Flask API for a butcher shop: cuts priced per kilogram, orders by weight,
stock decrement/restore, and oversell protection. In-memory store.

## Endpoints

| Method | Path | Description |
|---|---|---|
| POST | `/cuts` | Add a cut `{name, price_per_kg, stock_kg}` (409 on duplicate name) |
| GET | `/cuts` / `/cuts/<id>` | List / fetch cuts |
| POST | `/cuts/<id>/restock` | Add stock `{kg}` |
| POST | `/orders` | Order `{customer_name, items: [{cut_id, weight_kg}]}` (409 if oversold) |
| GET | `/orders` / `/orders/<id>` | List / fetch orders |
| POST | `/orders/<id>/complete` | Complete a pending order |
| POST | `/orders/<id>/cancel` | Cancel a pending order, restoring stock |
| GET | `/summary` | Order counts, completed revenue, stock value |

Validation errors return `400 {"error": ...}`, unknown ids `404`.

## Example

```bash
curl -X POST localhost:5000/cuts -H 'Content-Type: application/json' \
  -d '{"name": "Beef Steak", "price_per_kg": 2400, "stock_kg": 10}'
curl -X POST localhost:5000/orders -H 'Content-Type: application/json' \
  -d '{"customer_name": "Usman", "items": [{"cut_id": 1, "weight_kg": 1.5}]}'
# -> total 3600.0, beef stock drops to 8.5 kg
```

Run the demo: `python -m butcher_api.demo` (or `python butcher_api/demo.py`).
