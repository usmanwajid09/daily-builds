"""Fencing club API: pistes, bouts/classes by weapon, gear stock, revenue."""
import re
from datetime import date

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
WEAPONS = {"foil", "epee", "sabre"}
KINDS = {"bout", "class"}
GEAR_PRICE = 6.0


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
    pistes, sessions, bookings, gear_stock = {}, {}, {}, {}
    counters = {"piste": 0, "session": 0, "booking": 0}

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

    @app.post("/pistes")
    def create_piste():
        data = request.get_json(silent=True) or {}
        if not isinstance(data.get("name"), str) or not data["name"].strip():
            return err("name is required", 400)
        price = data.get("price_per_hour")
        if not _is_num(price) or price <= 0:
            return err("price_per_hour must be positive", 400)
        if any(p["name"].lower() == data["name"].strip().lower() for p in pistes.values()):
            return err("piste already exists", 409)
        counters["piste"] += 1
        p = {"id": counters["piste"], "name": data["name"].strip(),
             "price_per_hour": round(float(price), 2)}
        pistes[p["id"]] = p
        return jsonify(p), 201

    @app.get("/pistes")
    def list_pistes():
        return jsonify({"pistes": list(pistes.values())})

    @app.get("/pistes/<int:piste_id>")
    def get_piste(piste_id):
        p = pistes.get(piste_id)
        return jsonify(p) if p else err("piste not found", 404)

    @app.post("/gear")
    def add_gear():
        data = request.get_json(silent=True) or {}
        weapon, qty = data.get("weapon"), data.get("quantity")
        if weapon not in WEAPONS:
            return err(f"weapon must be one of {sorted(WEAPONS)}", 400)
        if not _is_int(qty) or not 1 <= qty <= 50:
            return err("quantity must be 1-50", 400)
        gear_stock[weapon] = gear_stock.get(weapon, 0) + qty
        return jsonify({"weapon": weapon, "stock": gear_stock[weapon]}), 201

    @app.get("/gear")
    def list_gear():
        return jsonify({"gear": [{"weapon": w, "stock": gear_stock[w]}
                                 for w in sorted(gear_stock)]})

    @app.post("/sessions")
    def create_session():
        data = request.get_json(silent=True) or {}
        pid = data.get("piste_id")
        if not _is_int(pid):
            return err("piste_id must be an integer", 400)
        if pid not in pistes:
            return err("piste not found", 404)
        if not isinstance(data.get("title"), str) or not data["title"].strip():
            return err("title is required", 400)
        kind, weapon = data.get("kind", "class"), data.get("weapon")
        if kind not in KINDS:
            return err(f"kind must be one of {sorted(KINDS)}", 400)
        if weapon not in WEAPONS:
            return err(f"weapon must be one of {sorted(WEAPONS)}", 400)
        if not _valid_date(data.get("date")):
            return err("date must be YYYY-MM-DD", 400)
        start, dur = data.get("start_hour"), data.get("duration_hours")
        if not _is_int(start) or not 0 <= start <= 23:
            return err("start_hour must be 0-23", 400)
        if not _is_int(dur) or not 1 <= dur <= 3:
            return err("duration_hours must be 1-3", 400)
        if start + dur > 23:
            return err("session must finish by 23:00", 400)
        capacity = data.get("capacity", 2 if kind == "bout" else 12)
        if not _is_int(capacity) or not 1 <= capacity <= 20:
            return err("capacity must be 1-20", 400)
        if kind == "bout" and capacity != 2:
            return err("a bout has exactly 2 spots", 400)
        price = data.get("price")
        if not _is_num(price) or price <= 0:
            return err("price must be positive", 400)
        if any(s["piste_id"] == pid and overlaps(data["date"], start, dur, s)
               for s in sessions.values()):
            return err("piste already in use then", 409)
        counters["session"] += 1
        s = {"id": counters["session"], "piste_id": pid,
             "title": data["title"].strip(), "kind": kind, "weapon": weapon,
             "date": data["date"], "start_hour": start, "duration_hours": dur,
             "capacity": capacity, "price": round(float(price), 2)}
        sessions[s["id"]] = s
        return jsonify(view(s)), 201

    @app.get("/sessions")
    def list_sessions():
        items = list(sessions.values())
        for key in ("weapon", "kind", "date"):
            val = request.args.get(key)
            if val is not None:
                items = [s for s in items if str(s[key]).lower() == val.lower()]
        pid = request.args.get("piste_id", type=int)
        if pid is not None:
            items = [s for s in items if s["piste_id"] == pid]
        items.sort(key=lambda s: (s["date"], s["start_hour"]))
        return jsonify({"sessions": [view(s) for s in items]})

    @app.get("/sessions/<int:session_id>")
    def get_session(session_id):
        s = sessions.get(session_id)
        return jsonify(view(s)) if s else err("session not found", 404)

    @app.post("/bookings")
    def create_booking():
        data = request.get_json(silent=True) or {}
        sid = data.get("session_id")
        if not _is_int(sid):
            return err("session_id must be an integer", 400)
        session = sessions.get(sid)
        if not session:
            return err("session not found", 404)
        fencer = data.get("fencer")
        if not isinstance(fencer, str) or not fencer.strip():
            return err("fencer is required", 400)
        spots = data.get("spots", 1)
        if not _is_int(spots) or spots < 1:
            return err("spots must be a positive integer", 400)
        gear = data.get("gear_rentals", 0)
        if not _is_int(gear) or not 0 <= gear <= spots:
            return err("gear_rentals must be 0 up to spots", 400)
        if any(b["session_id"] == sid and b["status"] == "confirmed"
               and b["fencer"].lower() == fencer.strip().lower() for b in bookings.values()):
            return err("fencer already booked on this session", 409)
        if spots > session["capacity"] - taken(sid):
            return err("not enough spots left", 409)
        if gear:
            busy = sum(b["gear_rentals"] for b in bookings.values()
                       if b["status"] == "confirmed"
                       and sessions[b["session_id"]]["weapon"] == session["weapon"]
                       and overlaps(session["date"], session["start_hour"],
                                    session["duration_hours"], sessions[b["session_id"]]))
            if busy + gear > gear_stock.get(session["weapon"], 0):
                return err(f"not enough {session['weapon']} gear in stock then", 409)
        counters["booking"] += 1
        b = {"id": counters["booking"], "session_id": sid, "fencer": fencer.strip(),
             "spots": spots, "gear_rentals": gear,
             "total": round(session["price"] * spots + gear * GEAR_PRICE, 2),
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

    def summary():
        conf = [b for b in bookings.values() if b["status"] == "confirmed"]
        by_weapon = {}
        for b in conf:
            w = sessions[b["session_id"]]["weapon"]
            by_weapon[w] = round(by_weapon.get(w, 0) + b["total"], 2)
        return {"total_revenue": round(sum(b["total"] for b in conf), 2),
                "bookings": len(conf), "sessions": len(sessions),
                "spots_sold": sum(b["spots"] for b in conf),
                "gear_rental_revenue": round(sum(b["gear_rentals"] for b in conf)
                                             * GEAR_PRICE, 2),
                "by_piste": {str(p["id"]): round(sum(
                    b["total"] for b in conf
                    if sessions[b["session_id"]]["piste_id"] == p["id"]), 2)
                    for p in pistes.values()},
                "by_weapon": by_weapon}

    @app.get("/revenue")
    def revenue():
        return jsonify(summary())

    @app.get("/summary")
    def summary_route():
        return jsonify(summary())

    return app
