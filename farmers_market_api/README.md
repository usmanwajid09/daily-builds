# farmers_market_api

Flask API for a farmers market: stalls, produce stock and prices,
sales that decrement stock (overselling rejected with 409),
restocking, a low-stock list and a revenue summary. In-memory store.

## Endpoints
- `POST /stalls` — `{name, vendor}` → 201 (409 on duplicate name)
- `GET /stalls`, `GET /stalls/<id>`
- `POST /stalls/<id>/products` — `{name, price, stock?}` → 201 (409 on duplicate product at the stall)
- `GET /products?stall_id=`, `GET /products/<id>`
- `POST /products/<id>/sell` — `{quantity}` (409 when stock is short)
- `POST /products/<id>/restock` — `{quantity}`
- `GET /low-stock?threshold=5`, `GET /summary`

Validation errors are JSON `{"error": ...}` with 400/404/409.

## Run
```
python farmers_market_api/demo.py
pytest tests/test_farmers_market_api.py
```
