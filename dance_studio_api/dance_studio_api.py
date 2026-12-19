"""Dance studio API: room/instructor clashes, partner styles need even seats."""
import re
from datetime import date

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
STYLES = {"salsa", "tango", "ballet", "hiphop", "contemporary"}
PARTNER_STYLES = {"salsa", "tango"}
LEVELS = {"beginner", "intermediate", "advanced"}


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
    classes, bookings = {}, {}
    counters = {"class": 0, "booking": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    def taken(cid):
        return sum(b["seats"] for b in bookings.values()
                   if b["class_id"] == cid and b["status"] == "confirmed")

    def view(c):
        t = taken(c["id"])
        return {**c, "seats_taken": t, "seats_left": c["capacity"] - t}

    @app.post("/classes")
    def create_class():
        data = request.get_json(silent=True) or {}
        for field in ("title", "instructor", "studio"):
            if not isinstance(data.get(field), str) or not data[field].strip():
                return err(f"{field} is required", 400)
        if not _valid_date(data.get("date")):
            return err("date must be YYYY-MM-DD", 400)
        start, dur = data.get("start_hour"), data.get("duration_hours")
        if not _is_int(start) or not 0 <= start <= 23:
            return err("start_hour must be 0-23", 400)
        if not _is_int(dur) or not 1 <= dur <= 4:
            return err("duration_hours must be 1-4", 400)
        if start + dur > 23:
            return err("class must finish by 23:00", 400)
        capacity = data.get("capacity")
        if not _is_int(capacity) or not 2 <= capacity <= 60:
            return err("capacity must be 2-60", 400)
        price = data.get("price")
        if not _is_num(price) or price <= 0:
            return err("price must be positive", 400)
        style = data.get("style")
        if style not in STYLES:
            return err(f"style must be one of {sorted(STYLES)}", 400)
        level = data.get("level", "beginner")
        if level not in LEVELS:
            return err("level must be beginner, intermediate or advanced", 400)
        for c in classes.values():
            overlap = (c["date"] == data["date"]
                       and start < c["start_hour"] + c["duration_hours"]
                       and c["start_hour"] < start + dur)
            if overlap and c["studio"].lower() == data["studio"].strip().lower():
                return err("studio already in use then", 409)
            if overlap and c["instructor"].lower() == data["instructor"].strip().lower():
                return err("instructor already teaching then", 409)
        counters["class"] += 1
        c = {"id": counters["class"], "title": data["title"].strip(),
             "instructor": data["instructor"].strip(),
             "studio": data["studio"].strip(), "date": data["date"],
             "start_hour": start, "duration_hours": dur, "capacity": capacity,
             "price": round(float(price), 2), "style": style, "level": level,
             "partner_required": style in PARTNER_STYLES}
        classes[c["id"]] = c
        return jsonify(view(c)), 201

    @app.get("/classes")
    def list_classes():
        items = list(classes.values())
        for key in ("instructor", "studio", "date", "style", "level"):
            val = request.args.get(key)
            if val is not None:
                items = [c for c in items if str(c[key]).lower() == val.lower()]
        items.sort(key=lambda c: (c["date"], c["start_hour"]))
        return jsonify({"classes": [view(c) for c in items]})

    @app.get("/classes/<int:class_id>")
    def get_class(class_id):
        c = classes.get(class_id)
        return jsonify(view(c)) if c else err("class not found", 404)

    @app.post("/bookings")
    def create_booking():
        data = request.get_json(silent=True) or {}
        cid = data.get("class_id")
        if not _is_int(cid):
            return err("class_id must be an integer", 400)
        c = classes.get(cid)
        if not c:
            return err("class not found", 404)
        customer = data.get("customer")
        if not isinstance(customer, str) or not customer.strip():
            return err("customer is required", 400)
        seats = data.get("seats", 1)
        if not _is_int(seats) or seats < 1:
            return err("seats must be a positive integer", 400)
        if c["partner_required"] and seats % 2:
            return err("partner style: book an even number of seats", 400)
        if any(b["class_id"] == cid and b["status"] == "confirmed"
               and b["customer"].lower() == customer.strip().lower()
               for b in bookings.values()):
            return err("customer already booked on this class", 409)
        if seats > c["capacity"] - taken(cid):
            return err("class is full", 409)
        counters["booking"] += 1
        b = {"id": counters["booking"], "class_id": cid,
             "customer": customer.strip(), "seats": seats,
             "total": round(c["price"] * seats, 2), "status": "confirmed"}
        bookings[b["id"]] = b
        return jsonify(b), 201

    @app.get("/bookings")
    def list_bookings():
        items = list(bookings.values())
        cid = request.args.get("class_id", type=int)
        if cid is not None:
            items = [b for b in items if b["class_id"] == cid]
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
        by_style = {}
        for b in conf:
            style = classes[b["class_id"]]["style"]
            by_style[style] = round(by_style.get(style, 0) + b["total"], 2)
        return jsonify({
            "total_revenue": round(sum(b["total"] for b in conf), 2),
            "bookings": len(conf),
            "dancers": sum(b["seats"] for b in conf),
            "by_class": {str(c["id"]): round(sum(
                b["total"] for b in conf if b["class_id"] == c["id"]), 2)
                for c in classes.values()},
            "by_style": by_style})

    return app
