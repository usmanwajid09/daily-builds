# flower_shop_api

Flask API for a flower shop: bouquets with stem counts and stock, orders
that decrement stock and are rejected when they would oversell (409),
a $6 delivery fee that is waived on subtotals of $75 or more, restocking,
cancellations that return bouquets to stock, and revenue split into
merchandise and delivery fees by bouquet and occasion.

## Endpoints
- `POST /bouquets` `{name, flower, stems, price, stock?}`
- `GET /bouquets?flower=&in_stock=true&max_price=`, `GET /bouquets/<id>`
- `POST /bouquets/<id>/restock` `{quantity}`
- `POST /orders` `{bouquet_id, customer, recipient?, quantity?, delivery_date, occasion?}` — total = price x quantity + delivery fee
- `GET /orders?bouquet_id=&occasion=&delivery_date=&status=`, `GET /orders/<id>`, `POST /orders/<id>/cancel`
- `GET /revenue`

Run: `python flower_shop_api/demo.py` · Tests: `pytest tests/test_flower_shop_api.py -q`

Demo result: 2 Rose Dozen ($45) and 3 Tulip Bunch ($30) ordered, both
over the free-delivery threshold; ordering 6 more tulips than the 2 left
is rejected with 409. Total revenue $180, 5 bouquets / 48 stems sold.
