# juice_bar_api

Flask API for a juice bar: juices with ingredients and size price
multipliers (small 0.8x, medium 1.0x, large 1.4x), orders, loyalty points
(earn 1 per full 10 paid, redeem 1 point = 1 unit), daily revenue summary.
In-memory store.

## Endpoints

| Method | Path | Description |
|---|---|---|
| POST | `/juices` | Add juice `{name, base_price, ingredients}` (409 on duplicate) |
| GET | `/juices` / `/juices/<id>` | List / fetch (includes `size_prices`) |
| POST | `/customers` | Register loyalty customer `{name}` |
| GET | `/customers/<id>` | Fetch customer + points balance |
| POST | `/orders` | Order `{customer_id?, redeem_points?, order_date?, items: [{juice_id, size, quantity}]}` |
| GET | `/orders` / `/orders/<id>` | List / fetch orders |
| GET | `/summary/daily?date=YYYY-MM-DD` | Orders, revenue, points earned/redeemed |

Validation errors return `400 {"error": ...}`, unknown ids `404`,
insufficient points `409`.

## Example

```bash
curl -X POST localhost:5000/orders -H 'Content-Type: application/json' \
  -d '{"customer_id": 1, "items": [{"juice_id": 1, "size": "large", "quantity": 2}]}'
curl 'localhost:5000/summary/daily?date=2026-12-13'
```

Run the demo: `python juice_bar_api/demo.py`.
