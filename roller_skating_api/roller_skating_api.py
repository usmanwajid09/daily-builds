"""Roller skating API: sessions, skate stock by size, parties, revenue."""
import re
from datetime import date

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
SKATE_PRICE = 4.0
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


def create_app():
    app = Flask(__name__)
    sessions, bookings, parties, skate_stock = {}, {}, {}, {}
    counters = {"session": 0, "booking": 0, "party": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    def taken(sid):
        spots = sum(b["spots"] for b in bookings.values()
                    if b["session_id"] == sid and b["status"] == "confirmed")
        guests = sum(p["guests"] for p in parties.values()
                     if p["session_id"] == sid and p["status"] == "confirmed")
        return spots + guests

    def view(s):
        t = taken(s["id"])
        return {**s, "spots_taken": t, "spots_left": s["capacity"] - t}

    def rentals_ok(session, size, rentals):
        busy = 0
        for b in bookings.values():
            if b["status"] != "confirmed" or b["skate_size"] != size:
                continue
            other = sessions[b["session_id"]]
            if (other["date"] == session["date"]
                    and session["start_hour"] < other["start_hour"] + other["duration_hours"]
                    and other["start_hour"] < session["start_hour"] + session["duration_hours"]):
                busy += b["skate_rentals"]
        for p in parties.values():
            if p["status"] != "confirmed" or p["skate_size"] != size:
                continue
            other = sessions[p["session_id"]]
            if (other["date"] == session["date"]
                    and session["start_hour"] < other["start_hour"] + other["duration_hours"]
                    and other["start_hour"] < session["start_hour"] + session["duration_hours"]):
                busy += p["skate_rentals"]
        return busy + rentals <= skate_stock.get(size, 0)

    def check_rentals(data, spots):
        """Return (rentals, size, error_response)."""
        rentals, size = data.get("skate_rentals", 0), data.get("skate_size")
        if not _is_int(rentals) or not 0 <= rentals <= spots:
            return None, None, err("skate_rentals must be 0 up to spots/guests", 400)
        if rentals:
            if not _is_int(size) or not MIN_SIZE <= size <= MAX_SIZE:
                return None, None, err(f"skate_size must be {MIN_SIZE}-{MAX_SIZE}", 400)
        elif size is not None:
            return None, None, err("skate_size only with skate_rentals", 400)
        return rentals, size, None

    @app.post("/sessions")
    def create_session():
        data = request.get_json(silent=True) or {}
        if not isinstance(data.get("title"), str) or not data["title"].strip():
            return err("title is required", 400)
        if not _valid_date(data.get("date")):
            return err("date must be YYYY-MM-DD", 400)
        start, dur = data.get("start_hour"), data.get("duration_hours")
        if not _is_int(start) or not 0 <= start <= 23:
            return err("start_hour must be 0-23", 400)
        if not _is_int(dur) or not 1 <= dur <= 4:
            return err("duration_hours must be 1-4", 400)
        if start + dur > 23:
            return err("session must finish by 23:00", 400)
        capacity, price = data.get("capacity"), data.get("price")
        if not _is_int(capacity) or not 1 <= capacity <= 150:
            return err("capacity must be 1-150", 400)
        if not _is_num(price) or price <= 0:
            return err("price must be positive", 400)
        party_price = data.get("party_price_per_guest", price)
        if not _is_num(party_price) or party_price <= 0:
            return err("party_price_per_guest must be positive", 400)
        counters["session"] += 1
        s = {"id": counters["session"], "title": data["title"].strip(),
             "date": data["date"], "start_hour": start, "duration_hours": dur,
             "capacity": capacity, "price": round(float(price), 2),
             "party_price_per_guest": round(float(party_price), 2)}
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
        rentals, size, bad = check_rentals(data, spots)
        if bad:
            return bad
        if any(b["session_id"] == sid and b["status"] == "confirmed"
               and b["skater"].lower() == skater.strip().lower() for b in bookings.values()):
            return err("skater already booked on this session", 409)
        if spots > session["capacity"] - taken(sid):
            return err("not enough spots left", 409)
        if rentals and not rentals_ok(session, size, rentals):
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

    @app.post("/parties")
    def create_party():
        data = request.get_json(silent=True) or {}
        sid = data.get("session_id")
        if not _is_int(sid):
            return err("session_id must be an integer", 400)
        session = sessions.get(sid)
        if not session:
            return err("session not found", 404)
        host = data.get("host")
        if not isinstance(host, str) or not host.strip():
            return err("host is required", 400)
        guests = data.get("guests")
        if not _is_int(guests) or not 2 <= guests <= 60:
            return err("guests must be 2-60", 400)
        rentals, size, bad = check_rentals(data, guests)
        if bad:
            return bad
        if any(p["session_id"] == sid and p["status"] == "confirmed"
               and p["host"].lower() == host.strip().lower() for p in parties.values()):
            return err("host already has a party in this session", 409)
        if guests > session["capacity"] - taken(sid):
            return err("not enough spots left for this party", 409)
        if rentals and not rentals_ok(session, size, rentals):
            return err(f"not enough size {size} skates in stock then", 409)
        counters["party"] += 1
        p = {"id": counters["party"], "session_id": sid, "host": host.strip(),
             "guests": guests, "skate_rentals": rentals, "skate_size": size,
             "total": round(session["party_price_per_guest"] * guests
                            + rentals * SKATE_PRICE, 2),
             "status": "confirmed"}
        parties[p["id"]] = p
        return jsonify(p), 201

    @app.get("/parties")
    def list_parties():
        items = list(parties.values())
        sid = request.args.get("session_id", type=int)
        if sid is not None:
            items = [p for p in items if p["session_id"] == sid]
        return jsonify({"parties": items})

    @app.get("/parties/<int:party_id>")
    def get_party(party_id):
        p = parties.get(party_id)
        return jsonify(p) if p else err("party not found", 404)

    @app.post("/parties/<int:party_id>/cancel")
    def cancel_party(party_id):
        p = parties.get(party_id)
        if not p:
            return err("party not found", 404)
        if p["status"] == "cancelled":
            return err("party already cancelled", 409)
        p["status"] = "cancelled"
        return jsonify(p)

    def summary():
        conf = [b for b in bookings.values() if b["status"] == "confirmed"]
        party = [p for p in parties.values() if p["status"] == "confirmed"]
        return {"total_revenue": round(sum(b["total"] for b in conf)
                                       + sum(p["total"] for p in party), 2),
                "bookings": len(conf), "parties": len(party),
                "spots_sold": sum(b["spots"] for b in conf)
                + sum(p["guests"] for p in party),
                "party_revenue": round(sum(p["total"] for p in party), 2),
                "skate_rental_revenue": round(
                    (sum(b["skate_rentals"] for b in conf)
                     + sum(p["skate_rentals"] for p in party)) * SKATE_PRICE, 2),
                "by_session": {str(s["id"]): round(
                    sum(b["total"] for b in conf if b["session_id"] == s["id"])
                    + sum(p["total"] for p in party if p["session_id"] == s["id"]), 2)
                    for s in sessions.values()}}

    @app.get("/revenue")
    def revenue():
        return jsonify(summary())

    @app.get("/summary")
    def summary_route():
        return jsonify(summary())

    return app
