# Laundry API

A tiny REST laundry-service API built with Flask. Services are priced
per kilogram; orders snapshot each service's price at order time, so
later price changes never rewrite an old order. Orders move through
`received -> washing -> ready -> delivered`, or can be cancelled while
they are not yet delivered. Everything lives in an in-memory store
(fresh on every app start — nothing is written to disk), so it is ideal
for learning REST patterns and for testing with Flask's test client.

## Usage

```bash
pip install flask
python laundry_api/demo.py
```

The demo creates two services (Wash & Fold at PKR 250/kg, Dry Cleaning
at PKR 600/kg), places an order for 4 kg of Wash & Fold + 1.5 kg of
Dry Cleaning, advances it through washing, ready and delivered,
tries to advance it once more (rejected with 409), and prints the
summary.

To run the app for real:

```bash
flask --app "laundry_api.app:create_app" run
```

## API

| Method | Route | Description |
| ------ | ----- | ----------- |
| POST | `/services` | Create a service: `{"name", "price_per_kg": number > 0}` |
| GET | `/services` | List all services |
| GET | `/services/<id>` | Fetch one service |
| POST | `/orders` | Place an order: `{"customer_name", "items": [{"service_id", "weight_kg": number > 0}, ...]}` — prices are snapshotted per item, `total_cost` is the rounded sum of the line totals |
| GET | `/orders` | List all orders, optionally `?status=<status>` |
| GET | `/orders/summary` | `{"total_orders", "delivered_orders", "total_revenue"}` — revenue counts delivered orders only |
| GET | `/orders/<id>` | Fetch one order |
| POST | `/orders/<id>/advance` | Move the order one step forward: received -> washing -> ready -> delivered |
| POST | `/orders/<id>/cancel` | Cancel an order that is not delivered |

A service looks like
`{"id": 1, "name": "Wash & Fold", "price_per_kg": 250}`.

An order looks like
`{"id": 1, "customer_name": "Usman Wajid", "items": [{"service_id": 1, "service_name": "Wash & Fold", "weight_kg": 4, "price_per_kg": 250, "line_total": 1000}], "total_weight_kg": 4, "total_cost": 1000, "status": "received"}`.

Validation errors return `400` with `{"error": "..."}`; unknown
service/order ids and routes return `404`; advancing a delivered or
cancelled order, or cancelling a delivered order, returns `409`.

## Example output

Running `python laundry_api/demo.py` prints:

```
Created service: {'id': 1, 'name': 'Wash & Fold', 'price_per_kg': 250}
Created service: {'id': 2, 'name': 'Dry Cleaning', 'price_per_kg': 600}
Created order: {'customer_name': 'Usman Wajid', 'id': 1, 'items': [{'line_total': 1000, 'price_per_kg': 250, 'service_id': 1, 'service_name': 'Wash & Fold', 'weight_kg': 4}, {'line_total': 900.0, 'price_per_kg': 600, 'service_id': 2, 'service_name': 'Dry Cleaning', 'weight_kg': 1.5}], 'status': 'received', 'total_cost': 1900.0, 'total_weight_kg': 5.5}
Total cost: 1900.0 (4 kg x 250 = 1000, 1.5 kg x 600 = 900)
Total weight: 5.5 kg
Status: received
Advanced order 1: status is now washing
Advanced order 1: status is now ready
Advanced order 1: status is now delivered
Advancing a delivered order -> 409: {'error': 'order 1 is already delivered'}
Summary: {'delivered_orders': 1, 'total_orders': 1, 'total_revenue': 1900.0}
```

## Run tests

```bash
python -m pytest tests/test_laundry_api.py -v
```
