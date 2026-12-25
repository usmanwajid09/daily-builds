# comic_shop_api

Flask comic shop API: single-issue inventory with copy stock,
pull-list subscriptions to a series (stocking a new issue names the
active subscribers waiting for it), and orders that draw stock down.

## Endpoints

| Method | Path | Notes |
| --- | --- | --- |
| POST | `/comics` | `{title, issue_number, price, stock?, series?, publisher?}` → 201 + `pull_list_customers`; duplicate issue 409 |
| GET | `/comics?series=&in_stock=1`, `/comics/<id>` | list / one comic |
| POST | `/comics/<id>/restock` | `{quantity}` adds stock |
| POST | `/pull-lists` | `{customer, series}` → 201; duplicate active subscription 409 |
| GET | `/pull-lists?customer=&status=`, `/pull-lists/<id>` | list / one (+ in-stock `available_issues`) |
| POST | `/pull-lists/<id>/cancel` | cancelling twice → 409 |
| POST | `/orders` | `{customer, items: [{comic_id, quantity}]}` decrements stock → 201 |
| GET | `/orders`, `/orders/<id>` | list / one order |
| POST | `/orders/<id>/cancel` | restocks; cancelling twice → 409 |
| GET | `/summary` | revenue, copies sold/in stock, stock value, pull lists |

Validation failures return `400 {"error": ...}`, unknown comics,
orders, pull lists and routes return JSON `404`, and an order that
would oversell any comic returns `409` with no stock changed (orders
are checked in full first; duplicate line items are merged).

## Demo

```bash
python comic_shop_api/demo.py
```

## Tests

```bash
python -m pytest tests/test_comic_shop_api.py -q
```
