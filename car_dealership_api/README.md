# car_dealership_api

Flask API for a car dealership: inventory, test-drive bookings
(one active booking per car per slot), and one-time sales that
cancel the car's remaining test drives. In-memory store.

## Endpoints
- `POST /cars` — `{make, model, year, price, mileage}` → 201
- `GET /cars?status=&make=`, `GET /cars/<id>`
- `POST /cars/<id>/test-drives` — `{customer, slot}` → 201 (409 on slot clash or sold car)
- `GET /test-drives?car_id=&status=`, `POST /test-drives/<id>/cancel`
- `POST /cars/<id>/sell` — `{buyer, sale_price}` (defaults to asking price; 409 if already sold)
- `GET /revenue` — stock, cars sold, total sale revenue

Validation errors are JSON `{"error": ...}` with 400/404/409.

## Run
```
python car_dealership_api/demo.py
pytest tests/test_car_dealership_api.py
```
