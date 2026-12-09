# food_bank_api

Flask API for a food bank: donation lots with expiry dates, aggregated
inventory, low-stock and expiring-soon checks, and parcel distribution
that deducts unexpired stock FIFO by earliest expiry. In-memory store.

## Endpoints
- `POST /donations` — `{item, quantity, expiry_date, donor?}` → 201
- `GET /donations`, `GET /inventory`
- `GET /low-stock?threshold=10`
- `GET /expiring-soon?as_of=YYYY-MM-DD&days=7` — includes `expired` flag
- `POST /parcels` — `{recipient, items:[{item, quantity}], date?}` → 201 (409 if unexpired stock is short)
- `GET /parcels`, `GET /parcels/<id>`

Validation errors are JSON `{"error": ...}` with 400/404/409.

## Run
```
python food_bank_api/demo.py
pytest tests/test_food_bank_api.py
```
