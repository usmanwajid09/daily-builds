# repair_shop_api

Flask API for a repair shop: tickets with a strict status flow
(received → diagnosing → repairing → ready → collected) and cost
estimates that can be revised until collection. In-memory store.

## Endpoints
- `POST /tickets` — `{customer_name, device, issue, estimated_cost?, contact?}` → 201
- `GET /tickets?status=`, `GET /tickets/<id>`
- `POST /tickets/<id>/status` — `{status}`, next step only (409 otherwise)
- `POST /tickets/<id>/advance` — move to the next status
- `POST /tickets/<id>/estimate` — `{estimated_cost}` (409 once collected)
- `GET /stats` — counts by status and total estimated cost

Validation errors are JSON `{"error": ...}` with 400/404/409.

## Run
```
python repair_shop_api/demo.py
pytest tests/test_repair_shop_api.py
```
