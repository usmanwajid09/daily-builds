"""Pottery studio API: workshops limited by wheels, instructor clashes, revenue."""
import re
from datetime import date

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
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
    workshops, bookings = {}, {}
    counters = {"workshop": 0, "booking": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    def taken(wid):
        return sum(b["seats"] for b in bookings.values()
                   if b["workshop_id"] == wid and b["status"] == "confirmed")

    def view(w):
        t = taken(w["id"])
        return {**w, "seats_taken": t, "seats_left": w["wheels"] - t}

    @app.post("/workshops")
    def create_workshop():
        data = request.get_json(silent=True) or {}
        for field in ("title", "instructor"):
            if not isinstance(data.get(field), str) or not data[field].strip():
                return err(f"{field} is required", 400)
        if not _valid_date(data.get("date")):
            return err("date must be YYYY-MM-DD", 400)
        start, dur = data.get("start_hour"), data.get("duration_hours")
        if not _is_int(start) or not 0 <= start <= 23:
            return err("start_hour must be 0-23", 400)
        if not _is_int(dur) or not 1 <= dur <= 8:
            return err("duration_hours must be 1-8", 400)
        if start + dur > 22:
            return err("workshop must finish by 22:00", 400)
        wheels = data.get("wheels")
        if not _is_int(wheels) or not 1 <= wheels <= 30:
            return err("wheels must be 1-30", 400)
        price = data.get("price")
        if not _is_num(price) or price <= 0:
            return err("price must be positive", 400)
        level = data.get("level", "beginner")
        if level not in LEVELS:
            return err("level must be beginner, intermediate or advanced", 400)
        clay = data.get("clay_kg_per_person", 1.5)
        if not _is_num(clay) or not 0 < clay <= 10:
            return err("clay_kg_per_person must be in (0, 10]", 400)
        for w in workshops.values():
            if (w["instructor"].lower() == data["instructor"].strip().lower()
                    and w["date"] == data["date"]
                    and start < w["start_hour"] + w["duration_hours"]
                    and w["start_hour"] < start + dur):
                return err("instructor already teaching then", 409)
        counters["workshop"] += 1
        w = {"id": counters["workshop"], "title": data["title"].strip(),
             "instructor": data["instructor"].strip(), "date": data["date"],
             "start_hour": start, "duration_hours": dur, "wheels": wheels,
             "price": round(float(price), 2), "level": level,
             "clay_kg_per_person": float(clay)}
        workshops[w["id"]] = w
        return jsonify(view(w)), 201

    @app.get("/workshops")
    def list_workshops():
        items = list(workshops.values())
        for key in ("instructor", "date", "level"):
            val = request.args.get(key)
            if val is not None:
                items = [w for w in items if str(w[key]).lower() == val.lower()]
        items.sort(key=lambda w: (w["date"], w["start_hour"]))
        return jsonify({"workshops": [view(w) for w in items]})

    @app.get("/workshops/<int:workshop_id>")
    def get_workshop(workshop_id):
        w = workshops.get(workshop_id)
        return jsonify(view(w)) if w else err("workshop not found", 404)

    @app.post("/bookings")
    def create_booking():
        data = request.get_json(silent=True) or {}
        wid = data.get("workshop_id")
        if not _is_int(wid):
            return err("workshop_id must be an integer", 400)
        w = workshops.get(wid)
        if not w:
            return err("workshop not found", 404)
        customer = data.get("customer")
        if not isinstance(customer, str) or not customer.strip():
            return err("customer is required", 400)
        seats = data.get("seats", 1)
        if not _is_int(seats) or seats < 1:
            return err("seats must be a positive integer", 400)
        if any(b["workshop_id"] == wid and b["status"] == "confirmed"
               and b["customer"].lower() == customer.strip().lower()
               for b in bookings.values()):
            return err("customer already booked on this workshop", 409)
        if seats > w["wheels"] - taken(wid):
            return err("not enough wheels left", 409)
        counters["booking"] += 1
        b = {"id": counters["booking"], "workshop_id": wid,
             "customer": customer.strip(), "seats": seats,
             "total": round(w["price"] * seats, 2),
             "clay_kg": round(w["clay_kg_per_person"] * seats, 2),
             "status": "confirmed"}
        bookings[b["id"]] = b
        return jsonify(b), 201

    @app.get("/bookings")
    def list_bookings():
        items = list(bookings.values())
        wid = request.args.get("workshop_id", type=int)
        if wid is not None:
            items = [b for b in items if b["workshop_id"] == wid]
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
            "seats_sold": sum(b["seats"] for b in conf),
            "clay_kg_total": round(sum(b["clay_kg"] for b in conf), 2),
            "by_workshop": {str(w["id"]): round(sum(
                b["total"] for b in conf if b["workshop_id"] == w["id"]), 2)
                for w in workshops.values()}})

    return app
