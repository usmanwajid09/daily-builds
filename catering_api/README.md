# catering_api

Flask API for a catering business: menus priced per head
(standard £18, vegetarian £20, premium £32), orders totalled as
guests × per-head, a 30% deposit that confirms the booking, then
confirmed → preparing → delivered → completed. Deposits cannot
exceed the total; cancellation is only possible before delivery.
In-memory store.

## Endpoints
- `GET /menus` — per-head prices and the deposit fraction
- `POST /orders` — `{customer, event_date, menu, guests}` → 201, status `pending_deposit`
- `GET /orders?status=`, `GET /orders/<id>` (includes `balance_due`)
- `POST /orders/<id>/deposit` — `{amount}`; confirms once the deposit due is covered (409 on overpayment)
- `POST /orders/<id>/advance`, `POST /orders/<id>/cancel`
- `GET /upcoming` — open orders soonest first
- `GET /revenue` — total booked, deposits collected, balance outstanding

Validation errors are JSON `{"error": ...}` with 400/404/409.

## Run
```
python catering_api/demo.py
pytest tests/test_catering_api.py
```
