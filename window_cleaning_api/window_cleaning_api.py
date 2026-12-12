"""Window cleaning API: bookings priced by property size.

In-memory store, fresh on every app start. The price is a base rate by
property size plus 100 per window beyond the first ten, with 15% off for
recurring customers. One crew means one booking per date+time slot;
completing a recurring booking automatically schedules the next visit
four weeks later (if that slot is free). Revenue counts completed
bookings only.
"""
import re
from datetime import date, timedelta

from flask import Flask, jsonify, request

BASE_PRICES = {"small": 3000, "medium": 5000, "large": 8000, "commercial": 15000}
INCLUDED_WINDOWS = 10
EXTRA_WINDOW_PRICE = 100
RECURRING_DISCOUNT = 0.15
RECURRING_INTERVAL_DAYS = 28
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIME = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


def _err(message, status=400):
    return jsonify({"error": message}), status


def _body():
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else None


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _valid_date(value):
    if not isinstance(value, str) or not _DATE.match(value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def price_for(property_size, windows, recurring):
    price = BASE_PRICES[property_size]
    price += max(0, windows - INCLUDED_WINDOWS) * EXTRA_WINDOW_PRICE
    if recurring:
        price = round(price * (1 - RECURRING_DISCOUNT), 2)
    return price


def create_app():
    app = Flask(__name__)
    bookings = {}
    counter = {"booking": 0}

    def slot_taken(day, time, ignore_id=None):
        return any(b["date"] == day and b["time"] == time
                   and b["status"] != "cancelled" and b["id"] != ignore_id
                   for b in bookings.values())

    def add_booking(fields):
        counter["booking"] += 1
        booking = {"id": counter["booking"], **fields, "status": "booked"}
        bookings[booking["id"]] = booking
        return booking

    @app.get("/prices")
    def prices():
        return jsonify({"base_prices": BASE_PRICES,
                        "included_windows": INCLUDED_WINDOWS,
                        "extra_window_price": EXTRA_WINDOW_PRICE,
                        "recurring_discount": RECURRING_DISCOUNT})

    @app.post("/bookings")
    def create_booking():
        data = _body()
        if data is None:
            return _err("JSON object body required")
        customer, address = data.get("customer_name"), data.get("address")
        size, day, time = data.get("property_size"), data.get("date"), data.get("time")
        windows, recurring = data.get("windows", INCLUDED_WINDOWS), data.get("recurring", False)
        if not isinstance(customer, str) or not customer.strip():
            return _err("customer_name must be a non-empty string")
        if not isinstance(address, str) or not address.strip():
            return _err("address must be a non-empty string")
        if size not in BASE_PRICES:
            return _err(f"property_size must be one of {sorted(BASE_PRICES)}")
        if not _valid_date(day):
            return _err("date must be a valid YYYY-MM-DD date")
        if not isinstance(time, str) or not _TIME.match(time):
            return _err("time must be HH:MM (24-hour)")
        if not _is_int(windows) or windows <= 0:
            return _err("windows must be an integer > 0")
        if not isinstance(recurring, bool):
            return _err("recurring must be a boolean")
        if slot_taken(day, time):
            return _err("that date and time slot is already booked", 409)
        booking = add_booking({
            "customer_name": customer.strip(), "address": address.strip(),
            "property_size": size, "date": day, "time": time,
            "windows": windows, "recurring": recurring,
            "price": price_for(size, windows, recurring)})
        return jsonify(booking), 201

    @app.get("/bookings")
    def list_bookings():
        status, recurring = request.args.get("status"), request.args.get("recurring")
        if status is not None and status not in ("booked", "completed", "cancelled"):
            return _err("status must be booked, completed or cancelled")
        if recurring is not None and recurring not in ("true", "false"):
            return _err("recurring must be true or false")
        return jsonify([b for b in bookings.values()
                        if (status is None or b["status"] == status)
                        and (recurring is None or b["recurring"] == (recurring == "true"))])

    @app.get("/bookings/<int:booking_id>")
    def get_booking(booking_id):
        booking = bookings.get(booking_id)
        return jsonify(booking) if booking else _err("booking not found", 404)

    @app.post("/bookings/<int:booking_id>/reschedule")
    def reschedule(booking_id):
        booking = bookings.get(booking_id)
        if not booking:
            return _err("booking not found", 404)
        data = _body() or {}
        day, time = data.get("date"), data.get("time")
        if not _valid_date(day):
            return _err("date must be a valid YYYY-MM-DD date")
        if not isinstance(time, str) or not _TIME.match(time):
            return _err("time must be HH:MM (24-hour)")
        if booking["status"] != "booked":
            return _err(f"cannot reschedule a {booking['status']} booking", 409)
        if slot_taken(day, time, ignore_id=booking_id):
            return _err("that date and time slot is already booked", 409)
        booking["date"], booking["time"] = day, time
        return jsonify(booking)

    @app.post("/bookings/<int:booking_id>/complete")
    def complete(booking_id):
        booking = bookings.get(booking_id)
        if not booking:
            return _err("booking not found", 404)
        if booking["status"] != "booked":
            return _err(f"cannot complete a {booking['status']} booking", 409)
        booking["status"] = "completed"
        result = {**booking, "next_booking_id": None}
        if booking["recurring"]:
            next_day = (date.fromisoformat(booking["date"])
                        + timedelta(days=RECURRING_INTERVAL_DAYS)).isoformat()
            if not slot_taken(next_day, booking["time"]):
                nxt = add_booking({key: booking[key] for key in (
                    "customer_name", "address", "property_size", "time",
                    "windows", "recurring", "price") } | {"date": next_day})
                result["next_booking_id"] = nxt["id"]
                result["next_date"] = next_day
        return jsonify(result)

    @app.post("/bookings/<int:booking_id>/cancel")
    def cancel(booking_id):
        booking = bookings.get(booking_id)
        if not booking:
            return _err("booking not found", 404)
        if booking["status"] != "booked":
            return _err(f"cannot cancel a {booking['status']} booking", 409)
        booking["status"] = "cancelled"
        return jsonify(booking)

    @app.get("/revenue")
    def revenue():
        completed = [b for b in bookings.values() if b["status"] == "completed"]
        return jsonify({"completed_bookings": len(completed),
                        "total_revenue": round(sum(b["price"] for b in completed), 2),
                        "recurring_customers": len({b["customer_name"]
                                                     for b in bookings.values()
                                                     if b["recurring"]
                                                     and b["status"] != "cancelled"})})

    return app
