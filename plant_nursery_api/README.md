# plant_nursery_api

Flask API for a plant nursery: priced stock, multi-line orders
with an oversell guard (an order that exceeds stock on any line
is rejected whole with 409 and nothing is decremented), restocking,
low-stock listing, and cancellations that return plants to stock.
In-memory store.

## Endpoints
- `POST /plants` — `{name, price, stock}` → 201 (409 on duplicate name)
- `GET /plants?in_stock=true|false`, `GET /plants/<id>`
- `POST /plants/<id>/restock` — `{quantity}`
- `GET /low-stock?threshold=5` — plants at or below the threshold, scarcest first
- `POST /orders` — `{customer, items: [{plant_id, quantity}]}` → 201 with line totals
- `GET /orders`, `GET /orders/<id>`, `POST /orders/<id>/cancel`
- `GET /revenue` — non-cancelled order count, revenue, plants in stock

Validation errors are JSON `{"error": ...}` with 400/404/409.

## Run
```
python plant_nursery_api/demo.py
pytest tests/test_plant_nursery_api.py
```
