# bike_rental_api

Flask API for bike rental: bikes with hourly rates, rentals
(renting a bike that is already out is rejected with 409), returns
charged by whole hours rounded up, availability list and a revenue
summary. In-memory store.

## Endpoints
- `POST /bikes` — `{name, hourly_rate, type?}` → 201 (409 on duplicate name)
- `GET /bikes?status=`, `GET /bikes/available`, `GET /bikes/<id>`
- `POST /rentals` — `{bike_id, customer_name}` → 201 (409 if unavailable)
- `GET /rentals?status=`, `GET /rentals/<id>`
- `POST /rentals/<id>/return` — `{hours}` → charge = ceil(hours) × rate
- `GET /summary`

Validation errors are JSON `{"error": ...}` with 400/404/409.

## Run
```
python bike_rental_api/demo.py
pytest tests/test_bike_rental_api.py
```
