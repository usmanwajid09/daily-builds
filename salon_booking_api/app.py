"""Salon booking API: services, stylists, and bookings with double-booking protection.

In-memory Flask REST API. All state lives in the app instance created by
``create_app()``, so every test gets a fresh salon.
"""

from datetime import datetime, timedelta

from flask import Flask, jsonify, request

TIME_FMT = "%H:%M"
DATE_FMT = "%Y-%m-%d"


def _parse_date(value):
    try:
        return datetime.strptime(value, DATE_FMT).date()
    except (TypeError, ValueError):
        return None


def _parse_time(value):
    try:
        return datetime.strptime(value, TIME_FMT).time()
    except (TypeError, ValueError):
        return None


def _minutes(time_obj):
    return time_obj.hour * 60 + time_obj.minute


def _error(message, status):
    return jsonify({"error": message}), status


def create_app():
    app = Flask(__name__)
    app.config["services"] = {}
    app.config["stylists"] = {}
    app.config["bookings"] = {}
    app.config["next_id"] = {"service": 1, "stylist": 1, "booking": 1}

    def next_id(kind):
        nid = app.config["next_id"][kind]
        app.config["next_id"][kind] += 1
        return nid

    # ---- Services -----------------------------------------------------
    @app.route("/services", methods=["POST"])
    def create_service():
        data = request.get_json(silent=True) or {}
        name = data.get("name")
        duration = data.get("duration_minutes")
        price = data.get("price", 0)
        if not isinstance(name, str) or not name.strip():
            return _error("name is required and must be a non-empty string", 400)
        if not isinstance(duration, int) or isinstance(duration, bool) or duration <= 0:
            return _error("duration_minutes is required and must be a positive integer", 400)
        if not isinstance(price, (int, float)) or isinstance(price, bool) or price < 0:
            return _error("price must be a non-negative number", 400)
        sid = next_id("service")
        service = {"id": sid, "name": name.strip(),
                   "duration_minutes": duration, "price": price}
        app.config["services"][sid] = service
        return jsonify(service), 201

    @app.route("/services", methods=["GET"])
    def list_services():
        return jsonify(list(app.config["services"].values()))

    @app.route("/services/<int:service_id>", methods=["GET"])
    def get_service(service_id):
        service = app.config["services"].get(service_id)
        if service is None:
            return _error(f"service {service_id} not found", 404)
        return jsonify(service)

    # ---- Stylists -----------------------------------------------------
    @app.route("/stylists", methods=["POST"])
    def create_stylist():
        data = request.get_json(silent=True) or {}
        name = data.get("name")
        specialties = data.get("specialties", [])
        if not isinstance(name, str) or not name.strip():
            return _error("name is required and must be a non-empty string", 400)
        if not isinstance(specialties, list) or any(
                not isinstance(s, str) for s in specialties):
            return _error("specialties must be a list of strings", 400)
        sid = next_id("stylist")
        stylist = {"id": sid, "name": name.strip(), "specialties": specialties}
        app.config["stylists"][sid] = stylist
        return jsonify(stylist), 201

    @app.route("/stylists", methods=["GET"])
    def list_stylists():
        return jsonify(list(app.config["stylists"].values()))

    @app.route("/stylists/<int:stylist_id>/availability", methods=["GET"])
    def stylist_availability(stylist_id):
        if stylist_id not in app.config["stylists"]:
            return _error(f"stylist {stylist_id} not found", 404)
        date = request.args.get("date")
        if _parse_date(date) is None:
            return _error("query param date is required (YYYY-MM-DD)", 400)
        booked = [b for b in app.config["bookings"].values()
                  if b["stylist_id"] == stylist_id and b["date"] == date]
        booked.sort(key=lambda b: b["start_time"])
        return jsonify({"stylist_id": stylist_id, "date": date,
                        "booked_slots": [{"start_time": b["start_time"],
                                          "end_time": b["end_time"],
                                          "booking_id": b["id"]} for b in booked]})

    # ---- Bookings -----------------------------------------------------
    @app.route("/bookings", methods=["POST"])
    def create_booking():
        data = request.get_json(silent=True) or {}
        service_id = data.get("service_id")
        stylist_id = data.get("stylist_id")
        customer = data.get("customer_name")
        date = data.get("date")
        start_time = data.get("start_time")
        service = app.config["services"].get(service_id) \
            if isinstance(service_id, int) else None
        if service is None:
            return _error("service_id is required and must reference an existing service", 400)
        stylist = app.config["stylists"].get(stylist_id) \
            if isinstance(stylist_id, int) else None
        if stylist is None:
            return _error("stylist_id is required and must reference an existing stylist", 400)
        if not isinstance(customer, str) or not customer.strip():
            return _error("customer_name is required and must be a non-empty string", 400)
        if _parse_date(date) is None:
            return _error("date is required (YYYY-MM-DD)", 400)
        start = _parse_time(start_time)
        if start is None:
            return _error("start_time is required (HH:MM, 24-hour)", 400)
        start_min = _minutes(start)
        end_min = start_min + service["duration_minutes"]
        if end_min > 24 * 60:
            return _error("booking would run past midnight", 400)
        end_time = f"{end_min // 60:02d}:{end_min % 60:02d}"
        for b in app.config["bookings"].values():
            if b["stylist_id"] == stylist_id and b["date"] == date:
                b_start = _minutes(_parse_time(b["start_time"]))
                b_end = _minutes(_parse_time(b["end_time"]))
                if start_min < b_end and b_start < end_min:
                    return _error(
                        f"stylist {stylist_id} is already booked "
                        f"{b['start_time']}-{b['end_time']} on {date}", 409)
        bid = next_id("booking")
        booking = {"id": bid, "service_id": service_id, "stylist_id": stylist_id,
                   "customer_name": customer.strip(), "date": date,
                   "start_time": start_time, "end_time": end_time,
                   "service_name": service["name"], "price": service["price"]}
        app.config["bookings"][bid] = booking
        return jsonify(booking), 201

    @app.route("/bookings", methods=["GET"])
    def list_bookings():
        bookings = list(app.config["bookings"].values())
        date = request.args.get("date")
        if date:
            bookings = [b for b in bookings if b["date"] == date]
        return jsonify(bookings)

    @app.route("/bookings/<int:booking_id>", methods=["GET"])
    def get_booking(booking_id):
        booking = app.config["bookings"].get(booking_id)
        if booking is None:
            return _error(f"booking {booking_id} not found", 404)
        return jsonify(booking)

    @app.route("/bookings/<int:booking_id>", methods=["DELETE"])
    def cancel_booking(booking_id):
        if booking_id not in app.config["bookings"]:
            return _error(f"booking {booking_id} not found", 404)
        del app.config["bookings"][booking_id]
        return jsonify({"message": f"booking {booking_id} cancelled"})

    return app


if __name__ == "__main__":
    create_app().run(debug=True)
