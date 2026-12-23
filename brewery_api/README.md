# brewery_api

Flask brewery API: beers with pint stock, brew batches that top stock
up, taproom orders that draw it down, and a revenue summary.

## Endpoints

| Method | Path | Notes |
| --- | --- | --- |
| POST | `/beers` | `{name, style, abv, price_per_pint, stock_pints?}` → 201; duplicate name 409 |
| GET | `/beers`, `/beers/<id>` | list / one beer |
| POST | `/batches` | `{beer_id, volume_pints, brew_date?}` adds stock → 201 |
| GET | `/batches` | list batches |
| POST | `/orders` | `{customer, items: [{beer_id, pints}]}` decrements stock → 201 |
| GET | `/orders`, `/orders/<id>` | list / one order |
| POST | `/orders/<id>/cancel` | restocks; cancelling twice → 409 |
| GET | `/summary` | revenue, pints sold, stock and stock value |

Validation failures return `400 {"error": ...}`, unknown beers/orders
and unknown routes return JSON `404`, and an order that would oversell
any beer returns `409` with no stock changed (orders are checked in
full before anything is decremented; duplicate line items are merged).

## Demo

```bash
python brewery_api/demo.py
```

## Tests

```bash
python -m pytest tests/test_brewery_api.py -q
```
