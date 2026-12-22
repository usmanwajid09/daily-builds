"""Batting cage API: cages with pitch speeds, bookings, rentals, revenue."""
import re
from datetime import date

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
HELMET_STOCK = 12
TOKEN_PRICE, HELMET_PRICE = 1.0, 5.0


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


def _speeds(v):
    return (isinstance(v, list) and 1 <= len(v) <= 10
            and all(_is_int(s) and 30 <= s <= 100 for s in v)
            and len(set(v)) == len(v))


def create_app():
    app = Flask(__name__)
    cages, bookings = {}, {}
    counters = {"cage": 0, "booking": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    def overlaps(a_date, a_start, a_dur, b):
        return (a_date == b["date"] and a_start < b["start_hour"] + b["duration_hours"]
                and b["start_hour"] < a_start + a_dur)

    def view(c):
        return {**c, "bookings": sum(1 for b in bookings.values()
                                     if b["cage_id"] == c["id"] and b["status"] == "confirmed")}

    @app.post("/cages")
    def create_cage():
        data = request.get_json(silent=True) or {}
        if not isinstance(data.get("name"), str) or not data["name"].strip():
            return err("name is required", 400)
        price = data.get("price_per_hour")
        if not _is_num(price) or price <= 0:
            return err("price_per_hour must be positive", 400)
        if not _speeds(data.get("pitch_speeds")):
            return err("pitch_speeds must be 1-10 distinct speeds in mph, 30-100", 400)
        if any(c["name"].lower() == data["name"].strip().lower() for c in cages.values()):
            return err("cage already exists", 409)
        counters["cage"] += 1
        c = {"id": counters["cage"], "name": data["name"].strip(),
             "price_per_hour": round(float(price), 2),
             "pitch_speeds": sorted(data["pitch_speeds"])}
        cages[c["id"]] = c
        return jsonify(view(c)), 201

    @app.get("/cages")
    def list_cages():
        return jsonify({"cages": [view(c) for c in cages.values()]})

    @app.get("/cages/<int:cage_id>")
    def get_cage(cage_id):
        c = cages.get(cage_id)
        return jsonify(view(c)) if c else err("cage not found", 404)

    @app.post("/bookings")
    def create_booking():
        data = request.get_json(silent=True) or {}
        cid = data.get("cage_id")
        if not _is_int(cid):
            return err("cage_id must be an integer", 400)
        cage = cages.get(cid)
        if not cage:
            return err("cage not found", 404)
        if not isinstance(data.get("customer"), str) or not data["customer"].strip():
            return err("customer is required", 400)
        if not _valid_date(data.get("date")):
            return err("date must be YYYY-MM-DD", 400)
        start, dur = data.get("start_hour"), data.get("duration_hours")
        if not _is_int(start) or not 0 <= start <= 23:
            return err("start_hour must be 0-23", 400)
        if not _is_int(dur) or not 1 <= dur <= 4:
            return err("duration_hours must be 1-4", 400)
        if start + dur > 23:
            return err("booking must finish by 23:00", 400)
        speed = data.get("pitch_speed")
        if not _is_int(speed):
            return err("pitch_speed must be an integer (mph)", 400)
        if speed not in cage["pitch_speeds"]:
            return err(f"cage does not offer {speed} mph", 400)
        tokens = data.get("tokens", 0)
        helmets = data.get("helmet_rentals", 0)
        if not _is_int(tokens) or not 0 <= tokens <= 100:
            return err("tokens must be 0-100", 400)
        if not _is_int(helmets) or not 0 <= helmets <= 6:
            return err("helmet_rentals must be 0-6", 400)
        conf = [b for b in bookings.values() if b["status"] == "confirmed"]
        if any(b["cage_id"] == cid and overlaps(data["date"], start, dur, b) for b in conf):
            return err("cage already booked then", 409)
        busy = [b for b in conf if overlaps(data["date"], start, dur, b)]
        if sum(b["helmet_rentals"] for b in busy) + helmets > HELMET_STOCK:
            return err("not enough helmets in stock then", 409)
        counters["booking"] += 1
        total = (cage["price_per_hour"] * dur + tokens * TOKEN_PRICE
                 + helmets * HELMET_PRICE)
        b = {"id": counters["booking"], "cage_id": cid,
             "customer": data["customer"].strip(), "date": data["date"],
             "start_hour": start, "duration_hours": dur, "pitch_speed": speed,
             "tokens": tokens, "helmet_rentals": helmets,
             "total": round(total, 2), "status": "confirmed"}
        bookings[b["id"]] = b
        return jsonify(b), 201

    @app.get("/bookings")
    def list_bookings():
        items = list(bookings.values())
        cid = request.args.get("cage_id", type=int)
        if cid is not None:
            items = [b for b in items if b["cage_id"] == cid]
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
        return {"total_revenue": round(sum(b["total"] for b in conf), 2),
                "bookings": len(conf), "cages": len(cages),
                "rental_revenue": round(sum(b["tokens"] * TOKEN_PRICE
                                            + b["helmet_rentals"] * HELMET_PRICE
                                            for b in conf), 2),
                "by_cage": {str(c["id"]): round(sum(b["total"] for b in conf
                                                    if b["cage_id"] == c["id"]), 2)
                            for c in cages.values()}}

    @app.get("/revenue")
    def revenue():
        return jsonify(summary())

    @app.get("/summary")
    def summary_route():
        return jsonify(summary())

    return app
