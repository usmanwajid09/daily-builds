# museum_api

Flask API for a museum: exhibitions with a fixed capacity, ticket
purchases (buying past the remaining capacity is rejected with
409), cancellations that refund and restore capacity, and a
revenue/attendance summary. In-memory store.

## Endpoints
- `POST /exhibitions` — `{title, capacity, ticket_price}` → 201 (409 on duplicate title)
- `GET /exhibitions`, `GET /exhibitions/<id>` (includes `tickets_sold`, `remaining`)
- `POST /exhibitions/<id>/tickets` — `{buyer_name, quantity?}` → 201 (409 if sold out / short)
- `GET /tickets?exhibition_id=&status=`, `GET /tickets/<id>`
- `POST /tickets/<id>/cancel` — refund, capacity restored
- `GET /summary`

Validation errors are JSON `{"error": ...}` with 400/404/409.

## Run
```
python museum_api/demo.py
pytest tests/test_museum_api.py
```
