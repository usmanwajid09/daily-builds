# laundry_pickup_api

Flask API for laundry pickup orders, priced per kilogram by service
(wash 200, wash_iron 300, dry_clean 500, iron_only 120 PKR/kg).
In-memory store; status flow received → washing → ready → delivered,
cancellable before ready.

## Endpoints
- `GET /pricing` — rates per kg
- `POST /orders` — `{customer_name, items, weight_kg, service?, pickup_address?}` → 201 with computed `total`
- `GET /orders?status=&customer=` — list/filter
- `GET /orders/<id>`
- `POST /orders/<id>/advance` — next status (409 if delivered/cancelled)
- `POST /orders/<id>/cancel` — 409 once ready/delivered/cancelled

Validation errors are JSON `{"error": ...}` with 400/404/409.

## Run
```
python laundry_pickup_api/demo.py
pytest tests/test_laundry_pickup_api.py
```
