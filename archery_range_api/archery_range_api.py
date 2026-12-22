"""Archery range API: lanes by the hour, bow stock, instructors, revenue."""
import re
from datetime import date

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
DRAW_WEIGHTS = [15, 20, 25, 30, 35, 40, 45, 50]
EXPERIENCE = {"beginner", "intermediate", "advanced"}
BOW_PRICE = 8.0
INSTRUCTOR_PRICE_PER_HOUR = 15.0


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
    lanes, bookings, bow_stock = {}, {}, {}
    counters = {"lane": 0, "booking": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    def overlaps(d, start, dur, other):
        return (d == other["date"] and start < other["start_hour"] + other["duration_hours"]
                and other["start_hour"] < start + dur)

    def view(lane):
        return {**lane, "bookings": sum(1 for b in bookings.values()
                                        if b["lane_id"] == lane["id"]
                                        and b["status"] == "confirmed")}

    @app.post("/lanes")
    def create_lane():
        data = request.get_json(silent=True) or {}
        if not isinstance(data.get("name"), str) or not data["name"].strip():
            return err("name is required", 400)
        price = data.get("price_per_hour")
        if not _is_num(price) or price <= 0:
            return err("price_per_hour must be positive", 400)
        distance = data.get("max_distance_m", 30)
        if not _is_int(distance) or not 10 <= distance <= 90:
            return err("max_distance_m must be 10-90", 400)
        if any(l["name"].lower() == data["name"].strip().lower() for l in lanes.values()):
            return err("lane already exists", 409)
        counters["lane"] += 1
        lane = {"id": counters["lane"], "name": data["name"].strip(),
                "price_per_hour": round(float(price), 2), "max_distance_m": distance}
        lanes[lane["id"]] = lane
        return jsonify(view(lane)), 201

    @app.get("/lanes")
    def list_lanes():
        return jsonify({"lanes": [view(l) for l in lanes.values()]})

    @app.get("/lanes/<int:lane_id>")
    def get_lane(lane_id):
        lane = lanes.get(lane_id)
        return jsonify(view(lane)) if lane else err("lane not found", 404)

    @app.post("/bows")
    def add_bows():
        data = request.get_json(silent=True) or {}
        weight, qty = data.get("draw_weight"), data.get("quantity")
        if not _is_int(weight) or weight not in DRAW_WEIGHTS:
            return err(f"draw_weight must be one of {DRAW_WEIGHTS}", 400)
        if not _is_int(qty) or not 1 <= qty <= 50:
            return err("quantity must be 1-50", 400)
        bow_stock[weight] = bow_stock.get(weight, 0) + qty
        return jsonify({"draw_weight": weight, "stock": bow_stock[weight]}), 201

    @app.get("/bows")
    def list_bows():
        return jsonify({"bows": [{"draw_weight": w, "stock": bow_stock[w]}
                                 for w in sorted(bow_stock)]})

    @app.post("/bookings")
    def create_booking():
        data = request.get_json(silent=True) or {}
        lid = data.get("lane_id")
        if not _is_int(lid):
            return err("lane_id must be an integer", 400)
        lane = lanes.get(lid)
        if not lane:
            return err("lane not found", 404)
        archer = data.get("archer")
        if not isinstance(archer, str) or not archer.strip():
            return err("archer is required", 400)
        if not _valid_date(data.get("date")):
            return err("date must be YYYY-MM-DD", 400)
        start, dur = data.get("start_hour"), data.get("duration_hours")
        if not _is_int(start) or not 0 <= start <= 23:
            return err("start_hour must be 0-23", 400)
        if not _is_int(dur) or not 1 <= dur <= 3:
            return err("duration_hours must be 1-3", 400)
        if start + dur > 23:
            return err("booking must finish by 23:00", 400)
        experience = data.get("experience", "beginner")
        if experience not in EXPERIENCE:
            return err(f"experience must be one of {sorted(EXPERIENCE)}", 400)
        instructor = data.get("instructor")
        if instructor is not None and (not isinstance(instructor, str)
                                       or not instructor.strip()):
            return err("instructor must be a name", 400)
        if experience == "beginner" and not instructor:
            return err("beginners require an instructor", 400)
        weight = data.get("bow_draw_weight")
        if weight is not None and (not _is_int(weight) or weight not in DRAW_WEIGHTS):
            return err(f"bow_draw_weight must be one of {DRAW_WEIGHTS}", 400)
        conf = [b for b in bookings.values() if b["status"] == "confirmed"]
        if any(b["lane_id"] == lid and overlaps(data["date"], start, dur, b) for b in conf):
            return err("lane already booked then", 409)
        if weight is not None:
            busy = sum(1 for b in conf if b["bow_draw_weight"] == weight
                       and overlaps(data["date"], start, dur, b))
            if busy + 1 > bow_stock.get(weight, 0):
                return err(f"no {weight}lb bows in stock then", 409)
        counters["booking"] += 1
        total = lane["price_per_hour"] * dur
        if weight is not None:
            total += BOW_PRICE
        if instructor:
            total += INSTRUCTOR_PRICE_PER_HOUR * dur
        b = {"id": counters["booking"], "lane_id": lid, "archer": archer.strip(),
             "date": data["date"], "start_hour": start, "duration_hours": dur,
             "experience": experience,
             "instructor": instructor.strip() if instructor else None,
             "bow_draw_weight": weight, "total": round(total, 2),
             "status": "confirmed"}
        bookings[b["id"]] = b
        return jsonify(b), 201

    @app.get("/bookings")
    def list_bookings():
        items = list(bookings.values())
        lid = request.args.get("lane_id", type=int)
        if lid is not None:
            items = [b for b in items if b["lane_id"] == lid]
        if request.args.get("date"):
            items = [b for b in items if b["date"] == request.args["date"]]
        items.sort(key=lambda b: (b["date"], b["start_hour"]))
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
        by_experience = {}
        for b in conf:
            by_experience[b["experience"]] = round(
                by_experience.get(b["experience"], 0) + b["total"], 2)
        return {"total_revenue": round(sum(b["total"] for b in conf), 2),
                "bookings": len(conf), "lanes": len(lanes),
                "bow_rental_revenue": round(
                    sum(1 for b in conf if b["bow_draw_weight"] is not None) * BOW_PRICE, 2),
                "instructor_revenue": round(sum(
                    INSTRUCTOR_PRICE_PER_HOUR * b["duration_hours"]
                    for b in conf if b["instructor"]), 2),
                "by_lane": {str(l["id"]): round(sum(b["total"] for b in conf
                                                    if b["lane_id"] == l["id"]), 2)
                            for l in lanes.values()},
                "by_experience": by_experience}

    @app.get("/revenue")
    def revenue():
        return jsonify(summary())

    @app.get("/summary")
    def summary_route():
        return jsonify(summary())

    return app
