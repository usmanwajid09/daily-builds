"""REST bus-booking API built with Flask.

In-memory store, fresh for each app instance (nothing is written to
disk). All responses are JSON. Endpoints:

- ``POST /routes`` — create a bus route
- ``GET /routes`` — list all routes
- ``GET /routes/<id>`` — fetch one route
- ``GET /routes/search?origin=X&destination=Y&date=YYYY-MM-DD`` — search
- ``GET /routes/<id>/seats`` — seat map (seat numbers 1..total_seats)
- ``GET /routes/<id>/revenue`` — confirmed bookings + total fare for a route
- ``POST /bookings`` — book a seat
- ``GET /bookings`` — list bookings, optionally ``?route_id=<id>``
- ``GET /bookings/<id>`` — fetch one booking
- ``POST /bookings/<id>/cancel`` — cancel a booking (frees the seat)
- ``DELETE /bookings/<id>`` — cancel a booking (same as POST .../cancel)
"""
from datetime import datetime

from flask import Flask, jsonify, request


def create_app():
    """Return a Flask app with a fresh, empty in-memory booking store."""
    app = Flask(__name__)
    app.config["ROUTES"] = {}
    app.config["BOOKINGS"] = {}
    app.config["NEXT_ROUTE_ID"] = 1
    app.config["NEXT_BOOKING_ID"] = 1

    def _error(message, status):
        return jsonify({"error": message}), status

    def _valid_date(value):
        """Return True when value is a real YYYY-MM-DD date string."""
        if not isinstance(value, str):
            return False
        try:
            datetime.strptime(value, "%Y-%m-%d")
        except ValueError:
            return False
        return True

    def _valid_time(value):
        """Return True when value is a real HH:MM time string."""
        if not isinstance(value, str):
            return False
        try:
            datetime.strptime(value, "%H:%M")
        except ValueError:
            return False
        return True

    def _get_route(route_id):
        route = app.config["ROUTES"].get(route_id)
        if route is None:
            return None, _error(f"route {route_id} not found", 404)
        return route, None

    def _get_booking(booking_id):
        booking = app.config["BOOKINGS"].get(booking_id)
        if booking is None:
            return None, _error(f"booking {booking_id} not found", 404)
        return booking, None

    def _route_view(route):
        return {
            "id": route["id"],
            "name": route["name"],
            "origin": route["origin"],
            "destination": route["destination"],
            "date": route["date"],
            "departure_time": route["departure_time"],
            "fare_per_seat": route["fare_per_seat"],
            "total_seats": route["total_seats"],
        }

    def _booked_seats(route_id):
        return {
            b["seat_number"]
            for b in app.config["BOOKINGS"].values()
            if b["route_id"] == route_id and b["status"] == "confirmed"
        }

    # ---- Routes ---------------------------------------------------

    @app.post("/routes")
    def create_route():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("request body must be a JSON object", 400)
        for field in ("name", "origin", "destination", "date", "departure_time"):
            value = data.get(field)
            if not isinstance(value, str) or not value.strip():
                return _error(
                    f"{field} is required and must be a non-empty string", 400
                )
        if not _valid_date(data["date"]):
            return _error("date must be a valid date in YYYY-MM-DD format", 400)
        if not _valid_time(data["departure_time"]):
            return _error(
                "departure_time must be a valid time in HH:MM format", 400
            )
        fare = data.get("fare_per_seat")
        if isinstance(fare, bool) or not isinstance(fare, (int, float)):
            return _error("fare_per_seat is required and must be a number", 400)
        if fare <= 0:
            return _error("fare_per_seat must be a positive number", 400)
        total_seats = data.get("total_seats")
        if isinstance(total_seats, bool) or not isinstance(total_seats, int):
            return _error("total_seats is required and must be an integer", 400)
        if total_seats <= 0:
            return _error("total_seats must be a positive integer", 400)
        route_id = app.config["NEXT_ROUTE_ID"]
        app.config["NEXT_ROUTE_ID"] += 1
        route = {
            "id": route_id,
            "name": data["name"].strip(),
            "origin": data["origin"].strip(),
            "destination": data["destination"].strip(),
            "date": data["date"],
            "departure_time": data["departure_time"],
            "fare_per_seat": fare,
            "total_seats": total_seats,
        }
        app.config["ROUTES"][route_id] = route
        return jsonify(_route_view(route)), 201

    @app.get("/routes")
    def list_routes():
        routes = sorted(app.config["ROUTES"].values(), key=lambda r: r["id"])
        return jsonify([_route_view(r) for r in routes])

    @app.get("/routes/search")
    def search_routes():
        origin = request.args.get("origin")
        destination = request.args.get("destination")
        date = request.args.get("date")
        missing = [
            p for p, v in (
                ("origin", origin),
                ("destination", destination),
                ("date", date),
            ) if not v
        ]
        if missing:
            return _error(
                "search requires origin, destination and date query parameters; "
                f"missing: {', '.join(missing)}",
                400,
            )
        if not _valid_date(date):
            return _error("date must be a valid date in YYYY-MM-DD format", 400)
        matches = [
            _route_view(r)
            for r in sorted(app.config["ROUTES"].values(), key=lambda r: r["id"])
            if r["origin"].lower() == origin.strip().lower()
            and r["destination"].lower() == destination.strip().lower()
            and r["date"] == date
        ]
        return jsonify(matches)

    @app.get("/routes/<int:route_id>")
    def get_route(route_id):
        route, err = _get_route(route_id)
        if err is not None:
            return err
        return jsonify(_route_view(route))

    @app.get("/routes/<int:route_id>/seats")
    def route_seats(route_id):
        route, err = _get_route(route_id)
        if err is not None:
            return err
        booked = _booked_seats(route_id)
        seats = [
            {
                "seat_number": n,
                "status": "booked" if n in booked else "free",
            }
            for n in range(1, route["total_seats"] + 1)
        ]
        return jsonify(seats)

    @app.get("/routes/<int:route_id>/revenue")
    def route_revenue(route_id):
        route, err = _get_route(route_id)
        if err is not None:
            return err
        confirmed = [
            b for b in app.config["BOOKINGS"].values()
            if b["route_id"] == route_id and b["status"] == "confirmed"
        ]
        return jsonify({
            "route_id": route_id,
            "confirmed_bookings": len(confirmed),
            "total_fare": sum(b["fare"] for b in confirmed),
        })

    # ---- Bookings -------------------------------------------------

    @app.post("/bookings")
    def create_booking():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("request body must be a JSON object", 400)
        route_id = data.get("route_id")
        if isinstance(route_id, bool) or not isinstance(route_id, int):
            return _error("route_id is required and must be an integer", 400)
        route, err = _get_route(route_id)
        if err is not None:
            return err
        passenger = data.get("passenger_name")
        if not isinstance(passenger, str) or not passenger.strip():
            return _error(
                "passenger_name is required and must be a non-empty string", 400
            )
        seat_number = data.get("seat_number")
        if isinstance(seat_number, bool) or not isinstance(seat_number, int):
            return _error("seat_number is required and must be an integer", 400)
        if seat_number < 1 or seat_number > route["total_seats"]:
            return _error(
                f"seat_number must be between 1 and {route['total_seats']}",
                400,
            )
        if seat_number in _booked_seats(route_id):
            return _error(
                f"seat {seat_number} on route {route_id} is already booked", 409
            )
        booking_id = app.config["NEXT_BOOKING_ID"]
        app.config["NEXT_BOOKING_ID"] += 1
        booking = {
            "id": booking_id,
            "route_id": route_id,
            "passenger_name": passenger.strip(),
            "seat_number": seat_number,
            "fare": route["fare_per_seat"],
            "status": "confirmed",
        }
        app.config["BOOKINGS"][booking_id] = booking
        return jsonify(booking), 201

    @app.get("/bookings")
    def list_bookings():
        route_id = request.args.get("route_id")
        bookings = sorted(app.config["BOOKINGS"].values(), key=lambda b: b["id"])
        if route_id is not None:
            try:
                route_id_int = int(route_id)
            except ValueError:
                return _error("route_id must be an integer", 400)
            bookings = [b for b in bookings if b["route_id"] == route_id_int]
        return jsonify(bookings)

    @app.get("/bookings/<int:booking_id>")
    def get_booking(booking_id):
        booking, err = _get_booking(booking_id)
        if err is not None:
            return err
        return jsonify(booking)

    def _cancel_booking(booking_id):
        booking, err = _get_booking(booking_id)
        if err is not None:
            return err
        if booking["status"] == "cancelled":
            return _error(f"booking {booking_id} is already cancelled", 409)
        booking["status"] = "cancelled"
        return jsonify(booking)

    @app.post("/bookings/<int:booking_id>/cancel")
    def cancel_booking(booking_id):
        return _cancel_booking(booking_id)

    @app.delete("/bookings/<int:booking_id>")
    def delete_booking(booking_id):
        return _cancel_booking(booking_id)

    @app.errorhandler(404)
    def handle_404(exc):
        return _error("route not found", 404)

    return app
