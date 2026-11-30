# Salon Booking API

A small in-memory Flask REST API for a hair salon: services, stylists, and
bookings with double-booking protection.

## Endpoints

| Method | Route | Description |
| ------ | ----- | ----------- |
| POST | `/services` | Create a service (`name`, `duration_minutes`, `price`) |
| GET | `/services` | List all services |
| GET | `/services/<id>` | Get one service |
| POST | `/stylists` | Create a stylist (`name`, `specialties`) |
| GET | `/stylists` | List all stylists |
| GET | `/stylists/<id>/availability?date=YYYY-MM-DD` | Booked slots for a stylist on a day |
| POST | `/bookings` | Book a slot (`service_id`, `stylist_id`, `customer_name`, `date`, `start_time`) |
| GET | `/bookings` | List bookings (optional `?date=`) |
| GET | `/bookings/<id>` | Get one booking |
| DELETE | `/bookings/<id>` | Cancel a booking |

Booking end time is computed from the service duration. An overlapping
booking for the same stylist on the same day is rejected with `409`.
Bad input returns `400` with a clear message; unknown ids return `404`.

## Run the demo

```bash
python salon_booking_api/demo.py
```

## Example output

```
Created service #1: Haircut (45 min, Rs 1500)
Created stylist #1: Ayesha (Haircut, Colour)
Booked #1: Usman, 2026-12-01 10:00-10:45 (Rs 1500)
Double-booking at 10:30 rejected: 409 stylist 1 is already booked 10:00-10:45 on 2026-12-01
Booked #2: Sara, 2026-12-01 11:00-11:45
Stylist Ayesha booked slots on 2026-12-01: 10:00-10:45, 11:00-11:45
Total bookings: 2, total revenue: Rs 3000
```

## Tests

```bash
python -m pytest tests/test_salon_booking_api.py -q
```

9 tests: service validation, booking end-time calculation, double-booking
rejection (409), non-overlapping bookings allowed, availability, cancel + 404s.
