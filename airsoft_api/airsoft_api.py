"""Airsoft API: fields with capacity, game sessions, rental stock, revenue."""
import re
from datetime import date

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
GUN_PRICE, MASK_PRICE = 15.0, 5.0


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


def _players(v):
    return (isinstance(v, list) and 2 <= len(v) <= 100
            and all(isinstance(p, str) and p.strip() for p in v)
            and len({p.strip().lower() for p in v}) == len(v))


def create_app():
    app = Flask(__name__)
    fields, sessions = {}, {}
    counters = {"field": 0, "session": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    def overlaps(a_date, a_start, a_dur, b):
        return (a_date == b["date"] and a_start < b["start_hour"] + b["duration_hours"]
                and b["start_hour"] < a_start + a_dur)

    def view(f):
        return {**f, "sessions": sum(1 for s in sessions.values()
                                     if s["field_id"] == f["id"] and s["status"] == "confirmed")}

    @app.post("/fields")
    def create_field():
        data = request.get_json(silent=True) or {}
        if not isinstance(data.get("name"), str) or not data["name"].strip():
            return err("name is required", 400)
        capacity = data.get("capacity")
        if not _is_int(capacity) or not 2 <= capacity <= 200:
            return err("capacity must be 2-200", 400)
        price = data.get("price_per_player")
        if not _is_num(price) or price <= 0:
            return err("price_per_player must be positive", 400)
        guns = data.get("gun_stock", 20)
        masks = data.get("mask_stock", 20)
        if not _is_int(guns) or not 0 <= guns <= 200:
            return err("gun_stock must be 0-200", 400)
        if not _is_int(masks) or not 0 <= masks <= 200:
            return err("mask_stock must be 0-200", 400)
        if any(f["name"].lower() == data["name"].strip().lower() for f in fields.values()):
            return err("field already exists", 409)
        counters["field"] += 1
        f = {"id": counters["field"], "name": data["name"].strip(),
             "capacity": capacity, "price_per_player": round(float(price), 2),
             "gun_stock": guns, "mask_stock": masks}
        fields[f["id"]] = f
        return jsonify(view(f)), 201

    @app.get("/fields")
    def list_fields():
        return jsonify({"fields": [view(f) for f in fields.values()]})

    @app.get("/fields/<int:field_id>")
    def get_field(field_id):
        f = fields.get(field_id)
        return jsonify(view(f)) if f else err("field not found", 404)

    @app.post("/sessions")
    def create_session():
        data = request.get_json(silent=True) or {}
        fid = data.get("field_id")
        if not _is_int(fid):
            return err("field_id must be an integer", 400)
        field = fields.get(fid)
        if not field:
            return err("field not found", 404)
        if not _players(data.get("players")):
            return err("players must be 2-100 distinct names", 400)
        players = [p.strip() for p in data["players"]]
        if not _valid_date(data.get("date")):
            return err("date must be YYYY-MM-DD", 400)
        start, dur = data.get("start_hour"), data.get("duration_hours")
        if not _is_int(start) or not 0 <= start <= 23:
            return err("start_hour must be 0-23", 400)
        if not _is_int(dur) or not 1 <= dur <= 8:
            return err("duration_hours must be 1-8", 400)
        if start + dur > 23:
            return err("session must finish by 23:00", 400)
        guns = data.get("rental_guns", 0)
        masks = data.get("rental_masks", 0)
        if not _is_int(guns) or not 0 <= guns <= len(players):
            return err("rental_guns must be 0 to the player count", 400)
        if not _is_int(masks) or not 0 <= masks <= len(players):
            return err("rental_masks must be 0 to the player count", 400)
        conf = [s for s in sessions.values()
                if s["status"] == "confirmed" and s["field_id"] == fid]
        busy = [s for s in conf if overlaps(data["date"], start, dur, s)]
        booked = {p.lower() for s in busy for p in s["players"]}
        if any(p.lower() in booked for p in players):
            return err("a player is already in an overlapping session", 409)
        if sum(len(s["players"]) for s in busy) + len(players) > field["capacity"]:
            return err("field over capacity then", 409)
        if sum(s["rental_guns"] for s in busy) + guns > field["gun_stock"]:
            return err("not enough rental guns in stock then", 409)
        if sum(s["rental_masks"] for s in busy) + masks > field["mask_stock"]:
            return err("not enough rental masks in stock then", 409)
        counters["session"] += 1
        total = (len(players) * field["price_per_player"]
                 + guns * GUN_PRICE + masks * MASK_PRICE)
        s = {"id": counters["session"], "field_id": fid, "players": players,
             "date": data["date"], "start_hour": start, "duration_hours": dur,
             "rental_guns": guns, "rental_masks": masks,
             "total": round(total, 2), "status": "confirmed"}
        sessions[s["id"]] = s
        return jsonify(s), 201

    @app.get("/sessions")
    def list_sessions():
        items = list(sessions.values())
        fid = request.args.get("field_id", type=int)
        if fid is not None:
            items = [s for s in items if s["field_id"] == fid]
        if request.args.get("date"):
            items = [s for s in items if s["date"] == request.args["date"]]
        items.sort(key=lambda s: (s["date"], s["start_hour"]))
        return jsonify({"sessions": items})

    @app.get("/sessions/<int:session_id>")
    def get_session(session_id):
        s = sessions.get(session_id)
        return jsonify(s) if s else err("session not found", 404)

    @app.post("/sessions/<int:session_id>/cancel")
    def cancel_session(session_id):
        s = sessions.get(session_id)
        if not s:
            return err("session not found", 404)
        if s["status"] == "cancelled":
            return err("session already cancelled", 409)
        s["status"] = "cancelled"
        return jsonify(s)

    def summary():
        conf = [s for s in sessions.values() if s["status"] == "confirmed"]
        return {"total_revenue": round(sum(s["total"] for s in conf), 2),
                "sessions": len(conf), "fields": len(fields),
                "players": sum(len(s["players"]) for s in conf),
                "rental_revenue": round(sum(s["rental_guns"] * GUN_PRICE
                                            + s["rental_masks"] * MASK_PRICE
                                            for s in conf), 2),
                "by_field": {str(f["id"]): round(sum(s["total"] for s in conf
                                                     if s["field_id"] == f["id"]), 2)
                             for f in fields.values()}}

    @app.get("/revenue")
    def revenue():
        return jsonify(summary())

    @app.get("/summary")
    def summary_route():
        return jsonify(summary())

    return app
