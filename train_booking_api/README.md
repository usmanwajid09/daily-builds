# Train Booking API

A tiny REST train-booking API built with Flask. Trains and bookings live
in an in-memory store (fresh on every app start — nothing is written to
disk), so it is ideal for learning REST patterns and for testing with
Flask's test client.

## Why

Booking a seat is a classic CRUD-plus-rules problem: validate the inputs,
enforce a uniqueness rule (one passenger per seat), charge the right fare,
and free the seat again on cancellation. This app shows the shape of it —
JSON in, JSON out, proper status codes — without a database getting in the
way.

## Usage

```bash
pip install flask
python train_booking_api/demo.py
```

The demo creates a 5-seat train (Lahore → Karachi, 2026-12-20, PKR 2500
per seat), books seat 3, tries to double-book it (rejected with 409),
books seat 4, cancels the first booking, re-books seat 3, and prints the
seat map along the way.

To run the app for real:

```bash
flask --app "train_booking_api.app:create_app" run
```

## API

| Method | Route | Description |
| ------ | ----- | ----------- |
| POST | `/trains` | Create a train: `{"name", "origin", "destination", "date": "YYYY-MM-DD", "fare_per_seat": number > 0, "total_seats": int > 0}` |
| GET | `/trains` | List all trains |
| GET | `/trains/<id>` | Fetch one train |
| GET | `/trains/search?origin=X&destination=Y&date=YYYY-MM-DD` | Search trains (all three params required) |
| GET | `/trains/<id>/seats` | Seat map: seats 1..total_seats with `booked`/`free` status |
| POST | `/bookings` | Book a seat: `{"train_id", "passenger_name", "seat_number"}` — fare is the train's `fare_per_seat` |
| GET | `/bookings` | List all bookings, optionally `?train_id=<id>` |
| GET | `/bookings/<id>` | Fetch one booking |
| POST | `/bookings/<id>/cancel` | Cancel a booking (frees the seat) |
| DELETE | `/bookings/<id>` | Cancel a booking (same as POST .../cancel) |

A train looks like
`{"id": 1, "name": "Green Line Express", "origin": "Lahore", "destination": "Karachi", "date": "2026-12-20", "fare_per_seat": 2500, "total_seats": 5}`.

A booking looks like
`{"id": 1, "train_id": 1, "passenger_name": "Usman Wajid", "seat_number": 3, "fare": 2500, "status": "confirmed"}`.

Validation errors return `400` with `{"error": "..."}`; unknown ids and
routes return `404`; booking an already-booked seat returns `409`, and
cancelling an already-cancelled booking also returns `409`.

## Run tests

```bash
python -m pytest tests/test_train_booking_api.py -v
```
