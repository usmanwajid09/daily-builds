"""Cooking class API: one kitchen, station capacity, ingredient-cost margin."""
import re
from datetime import date

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
LEVELS = {"beginner", "intermediate", "advanced"}
DIETARY = {"none", "vegetarian", "vegan", "gluten_free", "halal"}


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
        return {**c, "seats_taken": t, "seats_left": c["stations"] - t}

    @app.post("/classes")
    def create_class():
        data = request.get_json(silent=True) or {}
        for field in ("title", "chef", "cuisine"):
            if not isinstance(data.get(field), str) or not data[field].strip():
                return err(f"{field} is required", 400)
        if not _valid_date(data.get("date")):
            return err("date must be YYYY-MM-DD", 400)
        start, dur = data.get("start_hour"), data.get("duration_hours")
        if not _is_int(start) or not 0 <= start <= 23:
            return err("start_hour must be 0-23", 400)
        if not _is_int(dur) or not 1 <= dur <= 8:
            return err("duration_hours must be 1-8", 400)
        if start + dur > 23:
            return err("class must finish by 23:00", 400)
        stations = data.get("stations")
        if not _is_int(stations) or not 1 <= stations <= 24:
            return err("stations must be 1-24", 400)
        price = data.get("price")
        if not _is_num(price) or price <= 0:
            return err("price must be positive", 400)
        cost = data.get("ingredient_cost_per_seat", 0)
        if not _is_num(cost) or cost < 0:
            return err("ingredient_cost_per_seat cannot be negative", 400)
        if cost >= price:
            return err("ingredient cost must be below the seat price", 400)
        level = data.get("level", "beginner")
        if level not in LEVELS:
            return err("level must be beginner, intermediate or advanced", 400)
        for c in classes.values():
            if (c["date"] == data["date"]
                    and start < c["start_hour"] + c["duration_hours"]
                    and c["start_hour"] < start + dur):
                return err("kitchen already in use then", 409)
        counters["class"] += 1
        c = {"id": counters["class"], "title": data["title"].strip(),
             "chef": data["chef"].strip(), "cuisine": data["cuisine"].strip(),
             "date": data["date"], "start_hour": start, "duration_hours": dur,
             "stations": stations, "price": round(float(price), 2),
             "ingredient_cost_per_seat": round(float(cost), 2), "level": level}
        classes[c["id"]] = c
        return jsonify(view(c)), 201

    @app.get("/classes")
    def list_classes():
        items = list(classes.values())
        for key in ("chef", "cuisine", "date", "level"):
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
        dietary = data.get("dietary", "none")
        if dietary not in DIETARY:
            return err(f"dietary must be one of {sorted(DIETARY)}", 400)
        if any(b["class_id"] == cid and b["status"] == "confirmed"
               and b["customer"].lower() == customer.strip().lower()
               for b in bookings.values()):
            return err("customer already booked on this class", 409)
        if seats > c["stations"] - taken(cid):
            return err("not enough stations left", 409)
        counters["booking"] += 1
        b = {"id": counters["booking"], "class_id": cid,
             "customer": customer.strip(), "seats": seats, "dietary": dietary,
             "total": round(c["price"] * seats, 2),
             "ingredient_cost": round(c["ingredient_cost_per_seat"] * seats, 2),
             "status": "confirmed"}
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
        total = round(sum(b["total"] for b in conf), 2)
        cost = round(sum(b["ingredient_cost"] for b in conf), 2)
        by_cuisine = {}
        for b in conf:
            cuisine = classes[b["class_id"]]["cuisine"]
            by_cuisine[cuisine] = round(by_cuisine.get(cuisine, 0) + b["total"], 2)
        return jsonify({
            "total_revenue": total, "ingredient_cost": cost,
            "gross_profit": round(total - cost, 2),
            "bookings": len(conf),
            "seats_sold": sum(b["seats"] for b in conf),
            "by_class": {str(c["id"]): round(sum(
                b["total"] for b in conf if b["class_id"] == c["id"]), 2)
                for c in classes.values()},
            "by_cuisine": by_cuisine})

    return app
