# Car Wash API

A tiny REST car wash booking API built with Flask. Wash packages and
bookings live in an in-memory store (fresh on every app start — nothing
is written to disk), so it is ideal for learning REST patterns and for
testing with Flask's test client.

## Why

Booking a wash is a classic CRUD-plus-rules problem: validate the
inputs, enforce a uniqueness rule (one wash bay, so one booking per
date + start time), snapshot the package price at booking time, and
add up revenue from completed bookings only. This app shows the shape
of it — JSON in, JSON out, proper status codes — without a database
getting in the way.

## Usage

```bash
pip install flask
python car_wash_api/demo.py
```

The demo creates two packages (Basic Wash 800 / 30 min, Premium Wash
2000 / 60 min), books the Premium Wash for 2026-12-20 at 10:00, tries
to book the same slot again (rejected with 409), books the Basic Wash
at 11:00, completes the first booking, prints the revenue summary, and
cancels the second booking.

To run the app for real:

```bash
flask --app "car_wash_api.app:create_app" run
```

## API

| Method | Route | Description |
| ------ | ----- | ----------- |
| POST | `/packages` | Create a wash package: `{"name", "price": number > 0, "duration_minutes": int > 0}` |
| GET | `/packages` | List all packages |
| GET | `/packages/<id>` | Fetch one package |
| POST | `/bookings` | Book a wash: `{"customer_name", "car_plate", "package_id", "date": "YYYY-MM-DD", "start_time": "HH:MM"}` — price is the package's price at booking time |
| GET | `/bookings` | List all bookings, optionally `?date=YYYY-MM-DD` |
| GET | `/bookings/<id>` | Fetch one booking |
| POST | `/bookings/<id>/complete` | Mark a booked booking completed |
| POST | `/bookings/<id>/cancel` | Cancel a booking (frees the slot) |
| GET | `/revenue` | `{"completed_bookings", "total_revenue"}` for completed bookings only, optionally `?date=YYYY-MM-DD` |

A package looks like
`{"id": 1, "name": "Basic Wash", "price": 800, "duration_minutes": 30}`.

A booking looks like
`{"id": 1, "customer_name": "Usman Wajid", "car_plate": "LHR-123", "package_id": 2, "date": "2026-12-20", "start_time": "10:00", "price": 2000, "status": "booked"}`.

Validation errors return `400` with `{"error": "..."}`; unknown
package/booking ids and routes return `404`; booking a slot that
already has a non-cancelled booking returns `409`, and completing or
cancelling a booking that is already completed or cancelled also
returns `409`.

## Example output

```
Created package: {'duration_minutes': 30, 'id': 1, 'name': 'Basic Wash', 'price': 800}
Created package: {'duration_minutes': 60, 'id': 2, 'name': 'Premium Wash', 'price': 2000}
Booked Premium Wash 2026-12-20 10:00: {'car_plate': 'LHR-123', 'customer_name': 'Usman Wajid', 'date': '2026-12-20', 'id': 1, 'package_id': 2, 'price': 2000, 'start_time': '10:00', 'status': 'booked'}
Second booking at 10:00 -> 409: {'error': 'slot 2026-12-20 10:00 is already booked'}
Booked Basic Wash 2026-12-20 11:00: {'car_plate': 'LHR-456', 'customer_name': 'Hamza', 'date': '2026-12-20', 'id': 2, 'package_id': 1, 'price': 800, 'start_time': '11:00', 'status': 'booked'}
Completed booking 1: {'car_plate': 'LHR-123', 'customer_name': 'Usman Wajid', 'date': '2026-12-20', 'id': 1, 'package_id': 2, 'price': 2000, 'start_time': '10:00', 'status': 'completed'}
Revenue: 1 completed booking(s), total revenue 2000
Cancelled booking 2: {'car_plate': 'LHR-456', 'customer_name': 'Hamza', 'date': '2026-12-20', 'id': 2, 'package_id': 1, 'price': 800, 'start_time': '11:00', 'status': 'cancelled'}
Final revenue: 1 completed booking(s), total revenue 2000
```

## Run tests

```bash
python -m pytest tests/test_car_wash_api.py -v
```
