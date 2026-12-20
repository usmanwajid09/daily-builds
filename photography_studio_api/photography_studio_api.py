"""Photography studio API: shoot sessions, deposits, photographer clashes."""
import re
from datetime import date

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
SHOOT_TYPES = {"wedding", "portrait", "product", "event", "newborn", "family"}
LOCATIONS = {"studio", "outdoor", "client_site"}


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
    sessions = {}
    counters = {"session": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    @app.post("/sessions")
    def create_session():
        data = request.get_json(silent=True) or {}
        for field in ("client", "photographer"):
            if not isinstance(data.get(field), str) or not data[field].strip():
                return err(f"{field} is required", 400)
        shoot_type = data.get("shoot_type")
        if shoot_type not in SHOOT_TYPES:
            return err(f"shoot_type must be one of {sorted(SHOOT_TYPES)}", 400)
        location = data.get("location", "studio")
        if location not in LOCATIONS:
            return err(f"location must be one of {sorted(LOCATIONS)}", 400)
        if not _valid_date(data.get("date")):
            return err("date must be YYYY-MM-DD", 400)
        start, dur = data.get("start_hour"), data.get("duration_hours", 1)
        if not _is_int(start) or not 0 <= start <= 23:
            return err("start_hour must be 0-23", 400)
        if not _is_int(dur) or not 1 <= dur <= 12:
            return err("duration_hours must be 1-12", 400)
        if start + dur > 24:
            return err("session must finish by midnight", 400)
        price = data.get("price")
        if not _is_num(price) or price <= 0:
            return err("price must be positive", 400)
        deposit_pct = data.get("deposit_percent", 25)
        if not _is_num(deposit_pct) or not 0 <= deposit_pct <= 100:
            return err("deposit_percent must be 0-100", 400)
        for other in sessions.values():
            overlap = (other["status"] != "cancelled"
                       and other["date"] == data["date"]
                       and start < other["start_hour"] + other["duration_hours"]
                       and other["start_hour"] < start + dur)
            if overlap and other["photographer"].lower() == data["photographer"].strip().lower():
                return err("photographer already booked then", 409)
            if overlap and location == "studio" and other["location"] == "studio":
                return err("studio already in use then", 409)
        price = round(float(price), 2)
        deposit = round(price * float(deposit_pct) / 100, 2)
        counters["session"] += 1
        s = {"id": counters["session"], "client": data["client"].strip(),
             "photographer": data["photographer"].strip(),
             "shoot_type": shoot_type, "location": location,
             "date": data["date"], "start_hour": start, "duration_hours": dur,
             "price": price, "deposit_percent": float(deposit_pct),
             "deposit": deposit, "balance_due": round(price - deposit, 2),
             "status": "confirmed"}
        sessions[s["id"]] = s
        return jsonify(s), 201

    @app.get("/sessions")
    def list_sessions():
        items = list(sessions.values())
        for key in ("photographer", "shoot_type", "location", "date", "status"):
            val = request.args.get(key)
            if val is not None:
                items = [s for s in items if str(s[key]).lower() == val.lower()]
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
        if s["status"] == "completed":
            return err("completed session cannot be cancelled", 409)
        s["status"] = "cancelled"
        return jsonify(s)

    @app.post("/sessions/<int:session_id>/complete")
    def complete_session(session_id):
        s = sessions.get(session_id)
        if not s:
            return err("session not found", 404)
        if s["status"] == "cancelled":
            return err("cancelled session cannot be completed", 409)
        if s["status"] == "completed":
            return err("session already completed", 409)
        s["status"] = "completed"
        return jsonify(s)

    @app.get("/revenue")
    def revenue():
        active = [s for s in sessions.values() if s["status"] != "cancelled"]
        confirmed = [s for s in active if s["status"] == "confirmed"]
        by_type, by_photographer = {}, {}
        for s in active:
            by_type[s["shoot_type"]] = round(
                by_type.get(s["shoot_type"], 0) + s["price"], 2)
            by_photographer[s["photographer"]] = round(
                by_photographer.get(s["photographer"], 0) + s["price"], 2)
        return jsonify({
            "total_revenue": round(sum(s["price"] for s in active), 2),
            "deposits_collected": round(sum(s["deposit"] for s in active), 2),
            "balance_due": round(sum(s["balance_due"] for s in confirmed), 2),
            "sessions": len(active),
            "completed": sum(1 for s in active if s["status"] == "completed"),
            "hours_booked": sum(s["duration_hours"] for s in active),
            "by_shoot_type": by_type, "by_photographer": by_photographer})

    return app
