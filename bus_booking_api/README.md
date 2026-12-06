# Bus Booking API

A tiny REST bus-booking API built with Flask. Routes and bookings live
in an in-memory store (fresh on every app start — nothing is written to
disk), so it is ideal for learning REST patterns and for testing with
Flask's test client.

## Why

Booking a seat is a classic CRUD-plus-rules problem: validate the inputs,
enforce a uniqueness rule (one passenger per seat), charge the right fare,
free the seat again on cancellation, and total up the revenue from
confirmed bookings only. This app shows the shape of it — JSON in, JSON
out, proper status codes — without a database getting in the way.

## Usage

```bash
pip install flask
python bus_booking_api/demo.py
```

The demo creates a 4-seat Daewoo Express route (Lahore → Islamabad,
2026-12-20, 08:00, PKR 1800 per seat), books seat 2, tries to
double-book it (rejected with 409), books seat 3, cancels the first
booking, re-books seat 2, and prints the final seat map and revenue
summary along the way.

To run the app for real:

```bash
flask --app "bus_booking_api.app:create_app" run
```

## API

| Method | Route | Description |
| ------ | ----- | ----------- |
| POST | `/routes` | Create a route: `{"name", "origin", "destination", "date": "YYYY-MM-DD", "departure_time": "HH:MM", "fare_per_seat": number > 0, "total_seats": int > 0}` |
| GET | `/routes` | List all routes |
| GET | `/routes/<id>` | Fetch one route |
| GET | `/routes/search?origin=X&destination=Y&date=YYYY-MM-DD` | Search routes (all three params required) |
| GET | `/routes/<id>/seats` | Seat map: seats 1..total_seats with `booked`/`free` status |
| GET | `/routes/<id>/revenue` | `{"route_id", "confirmed_bookings", "total_fare"}` — confirmed bookings only |
| POST | `/bookings` | Book a seat: `{"route_id", "passenger_name", "seat_number"}` — fare is the route's `fare_per_seat` |
| GET | `/bookings` | List all bookings, optionally `?route_id=<id>` |
| GET | `/bookings/<id>` | Fetch one booking |
| POST | `/bookings/<id>/cancel` | Cancel a booking (frees the seat) |
| DELETE | `/bookings/<id>` | Cancel a booking (same as POST .../cancel) |

A route looks like
`{"id": 1, "name": "Daewoo Express", "origin": "Lahore", "destination": "Islamabad", "date": "2026-12-20", "departure_time": "08:00", "fare_per_seat": 1800, "total_seats": 4}`.

A booking looks like
`{"id": 1, "route_id": 1, "passenger_name": "Usman Wajid", "seat_number": 2, "fare": 1800, "status": "confirmed"}`.

Validation errors return `400` with `{"error": "..."}`; unknown ids and
routes return `404`; booking an already-booked seat returns `409`, and
cancelling an already-cancelled booking also returns `409`.

## Example output

```
Created route: {'date': '2026-12-20', 'departure_time': '08:00', 'destination': 'Islamabad', 'fare_per_seat': 1800, 'id': 1, 'name': 'Daewoo Express', 'origin': 'Lahore', 'total_seats': 4}
Seat map: 4 seats, 4 free
Booked seat 2: {'fare': 1800, 'id': 1, 'passenger_name': 'Usman Wajid', 'route_id': 1, 'seat_number': 2, 'status': 'confirmed'} (fare charged: 1800)
Double-booking seat 2 -> 409: {'error': 'seat 2 on route 1 is already booked'}
Booked seat 3: {'fare': 1800, 'id': 2, 'passenger_name': 'Hamza', 'route_id': 1, 'seat_number': 3, 'status': 'confirmed'} (fare charged: 1800)
Total fare charged for 2 bookings: 3600
Cancelled booking 1: {'fare': 1800, 'id': 1, 'passenger_name': 'Usman Wajid', 'route_id': 1, 'seat_number': 2, 'status': 'cancelled'}
Re-booked seat 2 after cancel: {'fare': 1800, 'id': 3, 'passenger_name': 'Hamza', 'route_id': 1, 'seat_number': 2, 'status': 'confirmed'}
Final seat map: 4 seats, 2 free, 2 booked
Revenue summary: {'confirmed_bookings': 2, 'route_id': 1, 'total_fare': 3600}
```

## Run tests

```bash
python -m pytest tests/test_bus_booking_api.py -v
```
