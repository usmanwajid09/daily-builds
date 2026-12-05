"""REST train-booking API built with Flask.

In-memory store, fresh for each app instance (nothing is written to
disk). All responses are JSON. Endpoints:

- ``POST /trains`` — create a train
- ``GET /trains`` — list all trains
- ``GET /trains/<id>`` — fetch one train
- ``GET /trains/search?origin=X&destination=Y&date=YYYY-MM-DD`` — search
- ``GET /trains/<id>/seats`` — seat map (seat numbers 1..total_seats)
- ``POST /bookings`` — book a seat
- ``GET /bookings`` — list bookings, optionally ``?train_id=<id>``
- ``GET /bookings/<id>`` — fetch one booking
- ``POST /bookings/<id>/cancel`` — cancel a booking (frees the seat)
- ``DELETE /bookings/<id>`` — cancel a booking (same as POST .../cancel)
"""
from datetime import datetime

from flask import Flask, jsonify, request


def create_app():
    """Return a Flask app with a fresh, empty in-memory booking store."""
    app = Flask(__name__)
    app.config["TRAINS"] = {}
    app.config["BOOKINGS"] = {}
    app.config["NEXT_TRAIN_ID"] = 1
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

    def _get_train(train_id):
        train = app.config["TRAINS"].get(train_id)
        if train is None:
            return None, _error(f"train {train_id} not found", 404)
        return train, None

    def _get_booking(booking_id):
        booking = app.config["BOOKINGS"].get(booking_id)
        if booking is None:
            return None, _error(f"booking {booking_id} not found", 404)
        return booking, None

    def _train_view(train):
        return {
            "id": train["id"],
            "name": train["name"],
            "origin": train["origin"],
            "destination": train["destination"],
            "date": train["date"],
            "fare_per_seat": train["fare_per_seat"],
            "total_seats": train["total_seats"],
        }

    def _booked_seats(train_id):
        return {
            b["seat_number"]
            for b in app.config["BOOKINGS"].values()
            if b["train_id"] == train_id and b["status"] == "confirmed"
        }

    # ---- Trains ---------------------------------------------------

    @app.post("/trains")
    def create_train():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("request body must be a JSON object", 400)
        for field in ("name", "origin", "destination", "date"):
            value = data.get(field)
            if not isinstance(value, str) or not value.strip():
                return _error(
                    f"{field} is required and must be a non-empty string", 400
                )
        if not _valid_date(data["date"]):
            return _error("date must be a valid date in YYYY-MM-DD format", 400)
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
        train_id = app.config["NEXT_TRAIN_ID"]
        app.config["NEXT_TRAIN_ID"] += 1
        train = {
            "id": train_id,
            "name": data["name"].strip(),
            "origin": data["origin"].strip(),
            "destination": data["destination"].strip(),
            "date": data["date"],
            "fare_per_seat": fare,
            "total_seats": total_seats,
        }
        app.config["TRAINS"][train_id] = train
        return jsonify(_train_view(train)), 201

    @app.get("/trains")
    def list_trains():
        trains = sorted(app.config["TRAINS"].values(), key=lambda t: t["id"])
        return jsonify([_train_view(t) for t in trains])

    @app.get("/trains/search")
    def search_trains():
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
            _train_view(t)
            for t in sorted(app.config["TRAINS"].values(), key=lambda t: t["id"])
            if t["origin"].lower() == origin.strip().lower()
            and t["destination"].lower() == destination.strip().lower()
            and t["date"] == date
        ]
        return jsonify(matches)

    @app.get("/trains/<int:train_id>")
    def get_train(train_id):
        train, err = _get_train(train_id)
        if err is not None:
            return err
        return jsonify(_train_view(train))

    @app.get("/trains/<int:train_id>/seats")
    def train_seats(train_id):
        train, err = _get_train(train_id)
        if err is not None:
            return err
        booked = _booked_seats(train_id)
        seats = [
            {
                "seat_number": n,
                "status": "booked" if n in booked else "free",
            }
            for n in range(1, train["total_seats"] + 1)
        ]
        return jsonify(seats)

    # ---- Bookings -------------------------------------------------

    @app.post("/bookings")
    def create_booking():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("request body must be a JSON object", 400)
        train_id = data.get("train_id")
        if isinstance(train_id, bool) or not isinstance(train_id, int):
            return _error("train_id is required and must be an integer", 400)
        train, err = _get_train(train_id)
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
        if seat_number < 1 or seat_number > train["total_seats"]:
            return _error(
                f"seat_number must be between 1 and {train['total_seats']}",
                400,
            )
        if seat_number in _booked_seats(train_id):
            return _error(
                f"seat {seat_number} on train {train_id} is already booked", 409
            )
        booking_id = app.config["NEXT_BOOKING_ID"]
        app.config["NEXT_BOOKING_ID"] += 1
        booking = {
            "id": booking_id,
            "train_id": train_id,
            "passenger_name": passenger.strip(),
            "seat_number": seat_number,
            "fare": train["fare_per_seat"],
            "status": "confirmed",
        }
        app.config["BOOKINGS"][booking_id] = booking
        return jsonify(booking), 201

    @app.get("/bookings")
    def list_bookings():
        train_id = request.args.get("train_id")
        bookings = sorted(app.config["BOOKINGS"].values(), key=lambda b: b["id"])
        if train_id is not None:
            try:
                train_id_int = int(train_id)
            except ValueError:
                return _error("train_id must be an integer", 400)
            bookings = [b for b in bookings if b["train_id"] == train_id_int]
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
