# ice_cream_api

Flask API for an ice cream shop: flavours stocked by the scoop, cone/cup
orders with toppings pricing, sold-out protection, bestseller summary.
In-memory store.

Cones: `cup` 0, `wafer` 20, `sugar` 40. Toppings: `sprinkles` 30,
`chocolate_sauce` 50, `nuts` 60, `cherry` 40.

## Endpoints

| Method | Path | Description |
|---|---|---|
| POST | `/flavours` | Add flavour `{name, price_per_scoop, stock_scoops}` (409 on duplicate) |
| GET | `/flavours` / `/flavours/<id>` | List / fetch flavours |
| POST | `/flavours/<id>/restock` | Add scoops `{scoops}` |
| GET | `/menu` | Cone and topping prices |
| POST | `/orders` | Order `{customer_name, cone_type?, toppings?, scoops: [{flavour_id, scoops}]}` (409 if sold out) |
| GET | `/orders` / `/orders/<id>` | List / fetch orders |
| POST | `/orders/<id>/cancel` | Cancel, restoring scoops |
| GET | `/summary/bestsellers` | Ranked scoops sold + revenue |

Validation errors return `400 {"error": ...}`, unknown ids `404`.

## Example

```bash
curl -X POST localhost:5000/orders -H 'Content-Type: application/json' \
  -d '{"customer_name": "Usman", "cone_type": "sugar", "toppings": ["sprinkles"], "scoops": [{"flavour_id": 1, "scoops": 2}]}'
curl localhost:5000/summary/bestsellers
```

Run the demo: `python ice_cream_api/demo.py`.
