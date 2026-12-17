"""Planetarium API: shows with seat capacity, bookings, schedule, revenue."""
import re

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
DEFAULT_PRICE = 12.00


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def create_app():
    app = Flask(__name__)
    shows, bookings = {}, {}
    counters = {"show": 0, "booking": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    def show_view(s):
        booked = sum(b["seats"] for b in bookings.values()
                     if b["show_id"] == s["id"] and b["status"] == "confirmed")
        return {**s, "seats_booked": booked, "seats_left": s["seats"] - booked}

    @app.post("/shows")
    def create_show():
        data = request.get_json(silent=True) or {}
        title = data.get("title")
        if not isinstance(title, str) or not title.strip():
            return err("title is required", 400)
        date = data.get("date")
        if not isinstance(date, str) or not DATE_RE.match(date):
            return err("date must be YYYY-MM-DD", 400)
        start_hour = data.get("start_hour")
        start_minute = data.get("start_minute", 0)
        duration = data.get("duration_minutes", 45)
        seats = data.get("seats")
        price = data.get("price", DEFAULT_PRICE)
        if not _is_int(start_hour) or not 0 <= start_hour <= 23:
            return err("start_hour must be 0-23", 400)
        if not _is_int(start_minute) or not 0 <= start_minute <= 59:
            return err("start_minute must be 0-59", 400)
        if not _is_int(duration) or not 10 <= duration <= 240:
            return err("duration_minutes must be 10-240", 400)
        if not _is_int(seats) or not 1 <= seats <= 1000:
            return err("seats must be 1-1000", 400)
        if not _is_num(price) or price < 0:
            return err("price must be non-negative", 400)
        start = start_hour * 60 + start_minute
        end = start + duration
        if end > 24 * 60:
            return err("show runs past midnight", 400)
        for s in shows.values():
            if (s["date"] == date and s["status"] == "scheduled"
                    and start < s["end_minutes"] and s["start_minutes"] < end):
                return err("another show already runs at that time", 409)
        counters["show"] += 1
        show = {"id": counters["show"], "title": title.strip(), "date": date,
                "start_hour": start_hour, "start_minute": start_minute,
                "duration_minutes": duration, "start_minutes": start,
                "end_minutes": end, "seats": seats, "price": round(price, 2),
                "status": "scheduled"}
        shows[show["id"]] = show
        return jsonify(show_view(show)), 201

    @app.get("/shows")
    def list_shows():
        items = list(shows.values())
        date = request.args.get("date")
        if date:
            items = [s for s in items if s["date"] == date]
        items.sort(key=lambda s: (s["date"], s["start_minutes"]))
        return jsonify({"shows": [show_view(s) for s in items]})

    @app.get("/schedule")
    def schedule():
        date = request.args.get("date")
        if not date or not DATE_RE.match(date):
            return err("date query parameter must be YYYY-MM-DD", 400)
        items = [s for s in shows.values()
                 if s["date"] == date and s["status"] == "scheduled"]
        items.sort(key=lambda s: s["start_minutes"])
        return jsonify({"date": date,
                        "schedule": [{"id": s["id"], "title": s["title"],
                                      "start_hour": s["start_hour"],
                                      "start_minute": s["start_minute"],
                                      "duration_minutes": s["duration_minutes"],
                                      "seats_left": show_view(s)["seats_left"]}
                                     for s in items]})

    @app.get("/shows/<int:show_id>")
    def get_show(show_id):
        show = shows.get(show_id)
        if not show:
            return err("show not found", 404)
        return jsonify(show_view(show))

    @app.post("/shows/<int:show_id>/cancel")
    def cancel_show(show_id):
        show = shows.get(show_id)
        if not show:
            return err("show not found", 404)
        if show["status"] == "cancelled":
            return err("show already cancelled", 409)
        show["status"] = "cancelled"
        for b in bookings.values():
            if b["show_id"] == show_id and b["status"] == "confirmed":
                b["status"] = "cancelled"
        return jsonify(show_view(show))

    @app.post("/bookings")
    def create_booking():
        data = request.get_json(silent=True) or {}
        show_id = data.get("show_id")
        if not _is_int(show_id):
            return err("show_id must be an integer", 400)
        show = shows.get(show_id)
        if not show:
            return err("show not found", 404)
        if show["status"] != "scheduled":
            return err("show is cancelled", 409)
        customer = data.get("customer")
        if not isinstance(customer, str) or not customer.strip():
            return err("customer is required", 400)
        seats = data.get("seats")
        if not _is_int(seats) or seats < 1:
            return err("seats must be a positive integer", 400)
        if seats > show_view(show)["seats_left"]:
            return err("not enough seats left for this show", 409)
        counters["booking"] += 1
        booking = {"id": counters["booking"], "show_id": show_id,
                   "customer": customer.strip(), "seats": seats,
                   "unit_price": show["price"],
                   "total": round(show["price"] * seats, 2),
                   "status": "confirmed"}
        bookings[booking["id"]] = booking
        return jsonify(booking), 201

    @app.get("/bookings")
    def list_bookings():
        items = list(bookings.values())
        show_id = request.args.get("show_id", type=int)
        if show_id is not None:
            items = [b for b in items if b["show_id"] == show_id]
        return jsonify({"bookings": items})

    @app.get("/bookings/<int:booking_id>")
    def get_booking(booking_id):
        booking = bookings.get(booking_id)
        if not booking:
            return err("booking not found", 404)
        return jsonify(booking)

    @app.post("/bookings/<int:booking_id>/cancel")
    def cancel_booking(booking_id):
        booking = bookings.get(booking_id)
        if not booking:
            return err("booking not found", 404)
        if booking["status"] == "cancelled":
            return err("booking already cancelled", 409)
        booking["status"] = "cancelled"
        return jsonify(booking)

    @app.get("/revenue")
    def revenue():
        confirmed = [b for b in bookings.values() if b["status"] == "confirmed"]
        return jsonify({"total_revenue": round(sum(b["total"] for b in confirmed), 2),
                        "seats_sold": sum(b["seats"] for b in confirmed),
                        "bookings": len(confirmed)})

    return app
