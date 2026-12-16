"""Go-kart API: karts, race sessions, lap times, fastest-lap leaderboard."""
import re

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
PRICE_PER_HOUR = 25.00


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def create_app():
    app = Flask(__name__)
    karts, sessions, laps = {}, {}, []
    counters = {"kart": 0, "session": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    @app.post("/karts")
    def create_kart():
        data = request.get_json(silent=True) or {}
        number = data.get("number")
        if not _is_int(number) or number < 1:
            return err("number must be a positive integer", 400)
        if any(k["number"] == number for k in karts.values()):
            return err("kart number already exists", 409)
        counters["kart"] += 1
        kart = {"id": counters["kart"], "number": number,
                "kart_type": data.get("kart_type", "standard"),
                "status": "available"}
        karts[kart["id"]] = kart
        return jsonify(kart), 201

    @app.get("/karts")
    def list_karts():
        items = list(karts.values())
        status = request.args.get("status")
        if status:
            items = [k for k in items if k["status"] == status]
        return jsonify({"karts": items})

    @app.get("/karts/<int:kart_id>")
    def get_kart(kart_id):
        kart = karts.get(kart_id)
        if not kart:
            return err("kart not found", 404)
        return jsonify(kart)

    @app.post("/karts/<int:kart_id>/status")
    def set_kart_status(kart_id):
        kart = karts.get(kart_id)
        if not kart:
            return err("kart not found", 404)
        status = (request.get_json(silent=True) or {}).get("status")
        if status not in ("available", "maintenance"):
            return err("status must be 'available' or 'maintenance'", 400)
        kart["status"] = status
        return jsonify(kart)

    @app.post("/sessions")
    def create_session():
        data = request.get_json(silent=True) or {}
        kart_id = data.get("kart_id")
        if not _is_int(kart_id):
            return err("kart_id must be an integer", 400)
        kart = karts.get(kart_id)
        if not kart:
            return err("kart not found", 404)
        driver = data.get("driver")
        if not isinstance(driver, str) or not driver.strip():
            return err("driver is required", 400)
        date = data.get("date")
        if not isinstance(date, str) or not DATE_RE.match(date):
            return err("date must be YYYY-MM-DD", 400)
        start_hour, hours = data.get("start_hour"), data.get("hours", 1)
        if not _is_int(start_hour) or not 0 <= start_hour <= 23:
            return err("start_hour must be 0-23", 400)
        if not _is_int(hours) or not 1 <= hours <= 3:
            return err("hours must be 1-3", 400)
        if start_hour + hours > 24:
            return err("session runs past closing (midnight)", 400)
        if kart["status"] != "available":
            return err("kart is under maintenance", 409)
        end_hour = start_hour + hours
        for s in sessions.values():
            if (s["kart_id"] == kart_id and s["date"] == date
                    and s["status"] == "confirmed"
                    and start_hour < s["end_hour"] and s["start_hour"] < end_hour):
                return err("kart already booked for that time slot", 409)
        counters["session"] += 1
        session = {"id": counters["session"], "kart_id": kart_id,
                   "driver": driver.strip(), "date": date,
                   "start_hour": start_hour, "end_hour": end_hour,
                   "hours": hours, "total": round(hours * PRICE_PER_HOUR, 2),
                   "status": "confirmed"}
        sessions[session["id"]] = session
        return jsonify(session), 201

    @app.get("/sessions")
    def list_sessions():
        items = list(sessions.values())
        date = request.args.get("date")
        if date:
            items = [s for s in items if s["date"] == date]
        return jsonify({"sessions": items})

    @app.get("/sessions/<int:session_id>")
    def get_session(session_id):
        session = sessions.get(session_id)
        if not session:
            return err("session not found", 404)
        return jsonify(session)

    @app.post("/sessions/<int:session_id>/cancel")
    def cancel_session(session_id):
        session = sessions.get(session_id)
        if not session:
            return err("session not found", 404)
        if session["status"] == "cancelled":
            return err("session already cancelled", 409)
        session["status"] = "cancelled"
        return jsonify(session)

    @app.post("/sessions/<int:session_id>/laps")
    def record_lap(session_id):
        session = sessions.get(session_id)
        if not session:
            return err("session not found", 404)
        if session["status"] != "confirmed":
            return err("cannot record laps for a cancelled session", 409)
        lap_time = (request.get_json(silent=True) or {}).get("lap_time_seconds")
        if not _is_num(lap_time) or not 5 < lap_time < 600:
            return err("lap_time_seconds must be a number between 5 and 600", 400)
        lap_number = sum(1 for l in laps if l["session_id"] == session_id) + 1
        lap = {"session_id": session_id, "driver": session["driver"],
               "kart_id": session["kart_id"], "lap_number": lap_number,
               "lap_time_seconds": round(float(lap_time), 3)}
        laps.append(lap)
        return jsonify(lap), 201

    @app.get("/sessions/<int:session_id>/laps")
    def list_laps(session_id):
        if session_id not in sessions:
            return err("session not found", 404)
        own = [l for l in laps if l["session_id"] == session_id]
        best = min((l["lap_time_seconds"] for l in own), default=None)
        return jsonify({"laps": own, "lap_count": len(own),
                        "fastest_lap_seconds": best})

    @app.get("/leaderboard")
    def leaderboard():
        best_by_driver = {}
        for lap in laps:
            cur = best_by_driver.get(lap["driver"])
            if cur is None or lap["lap_time_seconds"] < cur["fastest_lap_seconds"]:
                best_by_driver[lap["driver"]] = {
                    "driver": lap["driver"], "kart_id": lap["kart_id"],
                    "fastest_lap_seconds": lap["lap_time_seconds"]}
        ranked = sorted(best_by_driver.values(),
                        key=lambda e: e["fastest_lap_seconds"])
        return jsonify({"leaderboard": ranked[:10]})

    @app.get("/revenue")
    def revenue():
        active = [s for s in sessions.values() if s["status"] == "confirmed"]
        return jsonify({"sessions": len(active), "laps_recorded": len(laps),
                        "total_revenue": round(sum(s["total"] for s in active), 2)})

    return app


if __name__ == "__main__":
    create_app().run(debug=True)
