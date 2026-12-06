"""REST car wash booking API built with Flask.

In-memory store, fresh for each app instance (nothing is written to
disk). All responses are JSON. Endpoints:

- ``POST /packages`` — create a wash package
- ``GET /packages`` — list all packages
- ``GET /packages/<id>`` — fetch one package
- ``POST /bookings`` — book a wash (one wash bay, one booking per slot)
- ``GET /bookings`` — list bookings, optionally ``?date=YYYY-MM-DD``
- ``GET /bookings/<id>`` — fetch one booking
- ``POST /bookings/<id>/complete`` — mark a booking completed
- ``POST /bookings/<id>/cancel`` — cancel a booking
- ``GET /revenue`` — revenue from completed bookings, optionally ``?date=``
"""
from datetime import datetime

from flask import Flask, jsonify, request


def create_app():
    """Return a Flask app with a fresh, empty in-memory wash store."""
    app = Flask(__name__)
    app.config["PACKAGES"] = {}
    app.config["BOOKINGS"] = {}
    app.config["NEXT_PACKAGE_ID"] = 1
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

    def _get_package(package_id):
        package = app.config["PACKAGES"].get(package_id)
        if package is None:
            return None, _error(f"package {package_id} not found", 404)
        return package, None

    def _get_booking(booking_id):
        booking = app.config["BOOKINGS"].get(booking_id)
        if booking is None:
            return None, _error(f"booking {booking_id} not found", 404)
        return booking, None

    def _package_view(package):
        return {
            "id": package["id"],
            "name": package["name"],
            "price": package["price"],
            "duration_minutes": package["duration_minutes"],
        }

    def _booking_view(booking):
        return dict(booking)

    # ---- Packages -------------------------------------------------

    @app.post("/packages")
    def create_package():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("request body must be a JSON object", 400)
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            return _error("name is required and must be a non-empty string", 400)
        price = data.get("price")
        if isinstance(price, bool) or not isinstance(price, (int, float)):
            return _error("price is required and must be a number", 400)
        if price <= 0:
            return _error("price must be a positive number", 400)
        duration = data.get("duration_minutes")
        if isinstance(duration, bool) or not isinstance(duration, int):
            return _error(
                "duration_minutes is required and must be an integer", 400
            )
        if duration <= 0:
            return _error("duration_minutes must be a positive integer", 400)
        package_id = app.config["NEXT_PACKAGE_ID"]
        app.config["NEXT_PACKAGE_ID"] += 1
        package = {
            "id": package_id,
            "name": name.strip(),
            "price": price,
            "duration_minutes": duration,
        }
        app.config["PACKAGES"][package_id] = package
        return jsonify(_package_view(package)), 201

    @app.get("/packages")
    def list_packages():
        packages = sorted(app.config["PACKAGES"].values(), key=lambda p: p["id"])
        return jsonify([_package_view(p) for p in packages])

    @app.get("/packages/<int:package_id>")
    def get_package(package_id):
        package, err = _get_package(package_id)
        if err is not None:
            return err
        return jsonify(_package_view(package))

    # ---- Bookings -------------------------------------------------

    @app.post("/bookings")
    def create_booking():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("request body must be a JSON object", 400)
        for field in ("customer_name", "car_plate", "date", "start_time"):
            value = data.get(field)
            if not isinstance(value, str) or not value.strip():
                return _error(
                    f"{field} is required and must be a non-empty string", 400
                )
        if not _valid_date(data["date"]):
            return _error("date must be a valid date in YYYY-MM-DD format", 400)
        if not _valid_time(data["start_time"]):
            return _error("start_time must be a valid time in HH:MM format", 400)
        package_id = data.get("package_id")
        if isinstance(package_id, bool) or not isinstance(package_id, int):
            return _error("package_id is required and must be an integer", 400)
        package, err = _get_package(package_id)
        if err is not None:
            return err
        # One wash bay: one non-cancelled booking per date + start_time.
        for existing in app.config["BOOKINGS"].values():
            if (
                existing["status"] != "cancelled"
                and existing["date"] == data["date"]
                and existing["start_time"] == data["start_time"]
            ):
                return _error(
                    f"slot {data['date']} {data['start_time']} "
                    "is already booked",
                    409,
                )
        booking_id = app.config["NEXT_BOOKING_ID"]
        app.config["NEXT_BOOKING_ID"] += 1
        booking = {
            "id": booking_id,
            "customer_name": data["customer_name"].strip(),
            "car_plate": data["car_plate"].strip(),
            "package_id": package_id,
            "date": data["date"],
            "start_time": data["start_time"],
            "price": package["price"],
            "status": "booked",
        }
        app.config["BOOKINGS"][booking_id] = booking
        return jsonify(_booking_view(booking)), 201

    @app.get("/bookings")
    def list_bookings():
        date = request.args.get("date")
        bookings = sorted(app.config["BOOKINGS"].values(), key=lambda b: b["id"])
        if date is not None:
            if not _valid_date(date):
                return _error(
                    "date must be a valid date in YYYY-MM-DD format", 400
                )
            bookings = [b for b in bookings if b["date"] == date]
        return jsonify([_booking_view(b) for b in bookings])

    @app.get("/bookings/<int:booking_id>")
    def get_booking(booking_id):
        booking, err = _get_booking(booking_id)
        if err is not None:
            return err
        return jsonify(_booking_view(booking))

    @app.post("/bookings/<int:booking_id>/complete")
    def complete_booking(booking_id):
        booking, err = _get_booking(booking_id)
        if err is not None:
            return err
        if booking["status"] != "booked":
            return _error(
                f"booking {booking_id} is {booking['status']} "
                "and cannot be completed",
                409,
            )
        booking["status"] = "completed"
        return jsonify(_booking_view(booking))

    @app.post("/bookings/<int:booking_id>/cancel")
    def cancel_booking(booking_id):
        booking, err = _get_booking(booking_id)
        if err is not None:
            return err
        if booking["status"] != "booked":
            return _error(
                f"booking {booking_id} is {booking['status']} "
                "and cannot be cancelled",
                409,
            )
        booking["status"] = "cancelled"
        return jsonify(_booking_view(booking))

    # ---- Revenue --------------------------------------------------

    @app.get("/revenue")
    def revenue():
        date = request.args.get("date")
        if date is not None and not _valid_date(date):
            return _error("date must be a valid date in YYYY-MM-DD format", 400)
        completed = [
            b
            for b in app.config["BOOKINGS"].values()
            if b["status"] == "completed"
            and (date is None or b["date"] == date)
        ]
        return jsonify(
            {
                "completed_bookings": len(completed),
                "total_revenue": sum(b["price"] for b in completed),
            }
        )

    @app.errorhandler(404)
    def handle_404(exc):
        return _error("route not found", 404)

    return app
