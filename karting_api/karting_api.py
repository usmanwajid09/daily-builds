"""Karting API: single-track heats, kart capacity, minimum driver height."""
import re
from datetime import date

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _valid_date(v):
    if not isinstance(v, str) or not DATE_RE.match(v):
        return False
    try:
        date.fromisoformat(v)
        return True
    except ValueError:
        return False


def create_app():
    app = Flask(__name__)
    heats, bookings = {}, {}
    counters = {"heat": 0, "booking": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    def taken(hid):
        return sum(b["drivers"] for b in bookings.values()
                   if b["heat_id"] == hid and b["status"] == "confirmed")

    def view(h):
        t = taken(h["id"])
        return {**h, "karts_taken": t, "karts_left": h["karts"] - t}

    @app.post("/heats")
    def create_heat():
        data = request.get_json(silent=True) or {}
        if not isinstance(data.get("title"), str) or not data["title"].strip():
            return err("title is required", 400)
        if not _valid_date(data.get("date")):
            return err("date must be YYYY-MM-DD", 400)
        start = data.get("start_hour")
        minute = data.get("start_minute", 0)
        if not _is_int(start) or not 9 <= start <= 21:
            return err("start_hour must be 9-21", 400)
        if not _is_int(minute) or minute not in (0, 15, 30, 45):
            return err("start_minute must be 0, 15, 30 or 45", 400)
        dur = data.get("duration_minutes")
        if not _is_int(dur) or not 10 <= dur <= 60 or dur % 5:
            return err("duration_minutes must be a multiple of 5, 10-60", 400)
        if start * 60 + minute + dur > 22 * 60:
            return err("heat must finish by 22:00", 400)
        karts = data.get("karts")
        if not _is_int(karts) or not 1 <= karts <= 20:
            return err("karts must be 1-20", 400)
        price = data.get("price_per_driver")
        if not _is_num(price) or price <= 0:
            return err("price_per_driver must be positive", 400)
        min_height = data.get("min_height_cm", 140)
        if not _is_int(min_height) or not 100 <= min_height <= 180:
            return err("min_height_cm must be 100-180", 400)
        laps = data.get("laps", 15)
        if not _is_int(laps) or not 5 <= laps <= 50:
            return err("laps must be 5-50", 400)
        begin, end = start * 60 + minute, start * 60 + minute + dur
        for h in heats.values():
            h_begin = h["start_hour"] * 60 + h["start_minute"]
            if (h["date"] == data["date"] and begin < h_begin + h["duration_minutes"]
                    and h_begin < end):
                return err("track already booked then", 409)
        counters["heat"] += 1
        h = {"id": counters["heat"], "title": data["title"].strip(),
             "date": data["date"], "start_hour": start, "start_minute": minute,
             "duration_minutes": dur, "karts": karts,
             "price_per_driver": round(float(price), 2),
             "min_height_cm": min_height, "laps": laps}
        heats[h["id"]] = h
        return jsonify(view(h)), 201

    @app.get("/heats")
    def list_heats():
        items = list(heats.values())
        day = request.args.get("date")
        if day is not None:
            items = [h for h in items if h["date"] == day]
        items.sort(key=lambda h: (h["date"], h["start_hour"], h["start_minute"]))
        return jsonify({"heats": [view(h) for h in items]})

    @app.get("/heats/<int:heat_id>")
    def get_heat(heat_id):
        h = heats.get(heat_id)
        return jsonify(view(h)) if h else err("heat not found", 404)

    @app.post("/bookings")
    def create_booking():
        data = request.get_json(silent=True) or {}
        hid = data.get("heat_id")
        if not _is_int(hid):
            return err("heat_id must be an integer", 400)
        h = heats.get(hid)
        if not h:
            return err("heat not found", 404)
        customer = data.get("customer")
        if not isinstance(customer, str) or not customer.strip():
            return err("customer is required", 400)
        drivers = data.get("drivers", 1)
        if not _is_int(drivers) or drivers < 1:
            return err("drivers must be a positive integer", 400)
        shortest = data.get("shortest_height_cm")
        if not _is_int(shortest) or shortest <= 0:
            return err("shortest_height_cm is required", 400)
        if shortest < h["min_height_cm"]:
            return err(f"drivers must be at least {h['min_height_cm']}cm", 400)
        if any(b["heat_id"] == hid and b["status"] == "confirmed"
               and b["customer"].lower() == customer.strip().lower()
               for b in bookings.values()):
            return err("customer already booked on this heat", 409)
        if drivers > h["karts"] - taken(hid):
            return err("not enough karts left", 409)
        counters["booking"] += 1
        b = {"id": counters["booking"], "heat_id": hid,
             "customer": customer.strip(), "drivers": drivers,
             "shortest_height_cm": shortest,
             "total": round(h["price_per_driver"] * drivers, 2),
             "driver_laps": drivers * h["laps"], "status": "confirmed"}
        bookings[b["id"]] = b
        return jsonify(b), 201

    @app.get("/bookings")
    def list_bookings():
        items = list(bookings.values())
        hid = request.args.get("heat_id", type=int)
        if hid is not None:
            items = [b for b in items if b["heat_id"] == hid]
        return jsonify({"bookings": items})

    @app.get("/bookings/<int:booking_id>")
    def get_booking(booking_id):
        b = bookings.get(booking_id)
        return jsonify(b) if b else err("booking not found", 404)

    @app.post("/bookings/<int:booking_id>/cancel")
    def cancel_booking(booking_id):
        b = bookings.get(booking_id)
        if not b:
            return err("booking not found", 404)
        if b["status"] == "cancelled":
            return err("booking already cancelled", 409)
        b["status"] = "cancelled"
        return jsonify(b)

    @app.get("/revenue")
    def revenue():
        conf = [b for b in bookings.values() if b["status"] == "confirmed"]
        return jsonify({
            "total_revenue": round(sum(b["total"] for b in conf), 2),
            "bookings": len(conf),
            "drivers": sum(b["drivers"] for b in conf),
            "driver_laps": sum(b["driver_laps"] for b in conf),
            "by_heat": {str(h["id"]): round(sum(
                b["total"] for b in conf if b["heat_id"] == h["id"]), 2)
                for h in heats.values()}})

    return app
