"""Ice rink API: public sessions, skate rentals, private ice, revenue."""
import re
from datetime import date

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
SKATE_PRICE = 5.0
MIN_SIZE, MAX_SIZE = 28, 47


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


def _when(data):
    """Validate date/start/duration; return error message or None."""
    if not _valid_date(data.get("date")):
        return "date must be YYYY-MM-DD"
    start, dur = data.get("start_hour"), data.get("duration_hours")
    if not _is_int(start) or not 0 <= start <= 23:
        return "start_hour must be 0-23"
    if not _is_int(dur) or not 1 <= dur <= 4:
        return "duration_hours must be 1-4"
    if start + dur > 23:
        return "must finish by 23:00"
    return None


def create_app():
    app = Flask(__name__)
    sessions, bookings, private, skate_stock = {}, {}, {}, {}
    counters = {"session": 0, "booking": 0, "private": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    def overlaps(d, start, dur, other):
        return (d == other["date"] and start < other["start_hour"] + other["duration_hours"]
                and other["start_hour"] < start + dur)

    def taken(sid):
        return sum(b["spots"] for b in bookings.values()
                   if b["session_id"] == sid and b["status"] == "confirmed")

    def view(s):
        t = taken(s["id"])
        return {**s, "spots_taken": t, "spots_left": s["capacity"] - t}

    @app.post("/sessions")
    def create_session():
        data = request.get_json(silent=True) or {}
        if not isinstance(data.get("title"), str) or not data["title"].strip():
            return err("title is required", 400)
        if (msg := _when(data)):
            return err(msg, 400)
        capacity, price = data.get("capacity"), data.get("price")
        if not _is_int(capacity) or not 1 <= capacity <= 200:
            return err("capacity must be 1-200", 400)
        if not _is_num(price) or price <= 0:
            return err("price must be positive", 400)
        for p in private.values():
            if p["status"] == "confirmed" and overlaps(
                    data["date"], data["start_hour"], data["duration_hours"], p):
                return err("ice privately booked then", 409)
        counters["session"] += 1
        s = {"id": counters["session"], "title": data["title"].strip(),
             "date": data["date"], "start_hour": data["start_hour"],
             "duration_hours": data["duration_hours"], "capacity": capacity,
             "price": round(float(price), 2)}
        sessions[s["id"]] = s
        return jsonify(view(s)), 201

    @app.get("/sessions")
    def list_sessions():
        items = list(sessions.values())
        if request.args.get("date"):
            items = [s for s in items if s["date"] == request.args["date"]]
        items.sort(key=lambda s: (s["date"], s["start_hour"]))
        return jsonify({"sessions": [view(s) for s in items]})

    @app.get("/sessions/<int:session_id>")
    def get_session(session_id):
        s = sessions.get(session_id)
        return jsonify(view(s)) if s else err("session not found", 404)

    @app.post("/skates")
    def add_skates():
        data = request.get_json(silent=True) or {}
        size, qty = data.get("size"), data.get("quantity")
        if not _is_int(size) or not MIN_SIZE <= size <= MAX_SIZE:
            return err(f"size must be {MIN_SIZE}-{MAX_SIZE}", 400)
        if not _is_int(qty) or not 1 <= qty <= 100:
            return err("quantity must be 1-100", 400)
        skate_stock[size] = skate_stock.get(size, 0) + qty
        return jsonify({"size": size, "stock": skate_stock[size]}), 201

    @app.get("/skates")
    def list_skates():
        return jsonify({"skates": [{"size": s, "stock": skate_stock[s]}
                                   for s in sorted(skate_stock)]})

    @app.post("/bookings")
    def create_booking():
        data = request.get_json(silent=True) or {}
        sid = data.get("session_id")
        if not _is_int(sid):
            return err("session_id must be an integer", 400)
        session = sessions.get(sid)
        if not session:
            return err("session not found", 404)
        skater = data.get("skater")
        if not isinstance(skater, str) or not skater.strip():
            return err("skater is required", 400)
        spots = data.get("spots", 1)
        if not _is_int(spots) or spots < 1:
            return err("spots must be a positive integer", 400)
        rentals, size = data.get("skate_rentals", 0), data.get("skate_size")
        if not _is_int(rentals) or not 0 <= rentals <= spots:
            return err("skate_rentals must be 0 up to spots", 400)
        if rentals:
            if not _is_int(size) or not MIN_SIZE <= size <= MAX_SIZE:
                return err(f"skate_size must be {MIN_SIZE}-{MAX_SIZE}", 400)
        elif size is not None:
            return err("skate_size only with skate_rentals", 400)
        if any(b["session_id"] == sid and b["status"] == "confirmed"
               and b["skater"].lower() == skater.strip().lower() for b in bookings.values()):
            return err("skater already booked on this session", 409)
        if spots > session["capacity"] - taken(sid):
            return err("not enough spots left", 409)
        if rentals:
            busy = sum(b["skate_rentals"] for b in bookings.values()
                       if b["status"] == "confirmed" and b["skate_size"] == size
                       and overlaps(session["date"], session["start_hour"],
                                    session["duration_hours"], sessions[b["session_id"]]))
            if busy + rentals > skate_stock.get(size, 0):
                return err(f"not enough size {size} skates in stock then", 409)
        counters["booking"] += 1
        b = {"id": counters["booking"], "session_id": sid, "skater": skater.strip(),
             "spots": spots, "skate_rentals": rentals, "skate_size": size,
             "total": round(session["price"] * spots + rentals * SKATE_PRICE, 2),
             "status": "confirmed"}
        bookings[b["id"]] = b
        return jsonify(b), 201

    @app.get("/bookings")
    def list_bookings():
        items = list(bookings.values())
        sid = request.args.get("session_id", type=int)
        if sid is not None:
            items = [b for b in items if b["session_id"] == sid]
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

    @app.post("/private-bookings")
    def create_private():
        data = request.get_json(silent=True) or {}
        if not isinstance(data.get("name"), str) or not data["name"].strip():
            return err("name is required", 400)
        if (msg := _when(data)):
            return err(msg, 400)
        rate, guests = data.get("price_per_hour"), data.get("guests", 1)
        if not _is_num(rate) or rate <= 0:
            return err("price_per_hour must be positive", 400)
        if not _is_int(guests) or not 1 <= guests <= 200:
            return err("guests must be 1-200", 400)
        for other in list(sessions.values()) + [p for p in private.values()
                                                if p["status"] == "confirmed"]:
            if overlaps(data["date"], data["start_hour"], data["duration_hours"], other):
                return err("ice already in use then", 409)
        counters["private"] += 1
        p = {"id": counters["private"], "name": data["name"].strip(),
             "date": data["date"], "start_hour": data["start_hour"],
             "duration_hours": data["duration_hours"], "guests": guests,
             "price_per_hour": round(float(rate), 2),
             "total": round(float(rate) * data["duration_hours"], 2),
             "status": "confirmed"}
        private[p["id"]] = p
        return jsonify(p), 201

    @app.get("/private-bookings")
    def list_private():
        return jsonify({"private_bookings": list(private.values())})

    @app.post("/private-bookings/<int:private_id>/cancel")
    def cancel_private(private_id):
        p = private.get(private_id)
        if not p:
            return err("private booking not found", 404)
        if p["status"] == "cancelled":
            return err("private booking already cancelled", 409)
        p["status"] = "cancelled"
        return jsonify(p)

    def summary():
        conf = [b for b in bookings.values() if b["status"] == "confirmed"]
        priv = [p for p in private.values() if p["status"] == "confirmed"]
        return {"total_revenue": round(sum(b["total"] for b in conf)
                                       + sum(p["total"] for p in priv), 2),
                "bookings": len(conf), "private_bookings": len(priv),
                "spots_sold": sum(b["spots"] for b in conf),
                "skate_rental_revenue": round(sum(b["skate_rentals"] for b in conf)
                                              * SKATE_PRICE, 2),
                "private_revenue": round(sum(p["total"] for p in priv), 2),
                "by_session": {str(s["id"]): round(sum(b["total"] for b in conf
                                                       if b["session_id"] == s["id"]), 2)
                               for s in sessions.values()}}

    @app.get("/revenue")
    def revenue():
        return jsonify(summary())

    @app.get("/summary")
    def summary_route():
        return jsonify(summary())

    return app
