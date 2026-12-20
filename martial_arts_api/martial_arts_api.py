"""Martial arts dojo API: one mat, belt levels, class capacity, revenue."""
import re
from datetime import date

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
DISCIPLINES = {"karate", "taekwondo", "judo", "bjj", "muay_thai",
               "kung_fu", "aikido", "boxing"}
BELTS = ["white", "yellow", "orange", "green", "blue", "brown", "black"]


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
        return sum(b["spots"] for b in bookings.values()
                   if b["class_id"] == cid and b["status"] == "confirmed")

    def view(c):
        t = taken(c["id"])
        return {**c, "spots_taken": t, "spots_left": c["capacity"] - t}

    @app.post("/classes")
    def create_class():
        data = request.get_json(silent=True) or {}
        for field in ("title", "instructor"):
            if not isinstance(data.get(field), str) or not data[field].strip():
                return err(f"{field} is required", 400)
        discipline = data.get("discipline")
        if discipline not in DISCIPLINES:
            return err(f"discipline must be one of {sorted(DISCIPLINES)}", 400)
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
        if not _is_int(capacity) or not 1 <= capacity <= 40:
            return err("capacity must be 1-40", 400)
        price = data.get("price")
        if not _is_num(price) or price <= 0:
            return err("price must be positive", 400)
        min_belt = data.get("min_belt", "white")
        if min_belt not in BELTS:
            return err(f"min_belt must be one of {BELTS}", 400)
        for c in classes.values():
            if (c["date"] == data["date"]
                    and start < c["start_hour"] + c["duration_hours"]
                    and c["start_hour"] < start + dur):
                return err("mat already in use then", 409)
        counters["class"] += 1
        c = {"id": counters["class"], "title": data["title"].strip(),
             "instructor": data["instructor"].strip(),
             "discipline": discipline, "date": data["date"],
             "start_hour": start, "duration_hours": dur,
             "capacity": capacity, "price": round(float(price), 2),
             "min_belt": min_belt}
        classes[c["id"]] = c
        return jsonify(view(c)), 201

    @app.get("/classes")
    def list_classes():
        items = list(classes.values())
        for key in ("instructor", "discipline", "date", "min_belt"):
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
        student = data.get("student")
        if not isinstance(student, str) or not student.strip():
            return err("student is required", 400)
        spots = data.get("spots", 1)
        if not _is_int(spots) or spots < 1:
            return err("spots must be a positive integer", 400)
        belt = data.get("belt", "white")
        if belt not in BELTS:
            return err(f"belt must be one of {BELTS}", 400)
        if BELTS.index(belt) < BELTS.index(c["min_belt"]):
            return err(f"class requires at least a {c['min_belt']} belt", 400)
        if any(b["class_id"] == cid and b["status"] == "confirmed"
               and b["student"].lower() == student.strip().lower()
               for b in bookings.values()):
            return err("student already booked on this class", 409)
        if spots > c["capacity"] - taken(cid):
            return err("not enough spots left", 409)
        counters["booking"] += 1
        b = {"id": counters["booking"], "class_id": cid,
             "student": student.strip(), "spots": spots, "belt": belt,
             "total": round(c["price"] * spots, 2), "status": "confirmed"}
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

    def summary():
        conf = [b for b in bookings.values() if b["status"] == "confirmed"]
        by_discipline = {}
        for b in conf:
            d = classes[b["class_id"]]["discipline"]
            by_discipline[d] = round(by_discipline.get(d, 0) + b["total"], 2)
        return {
            "total_revenue": round(sum(b["total"] for b in conf), 2),
            "bookings": len(conf),
            "spots_sold": sum(b["spots"] for b in conf),
            "classes": len(classes),
            "by_class": {str(c["id"]): round(sum(
                b["total"] for b in conf if b["class_id"] == c["id"]), 2)
                for c in classes.values()},
            "by_discipline": by_discipline}

    @app.get("/revenue")
    def revenue():
        return jsonify(summary())

    @app.get("/summary")
    def summary_route():
        return jsonify(summary())

    return app
