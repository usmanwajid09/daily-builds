"""Snooker API: tables, bookings with cue rentals, frame scores, revenue."""
import re
from datetime import date

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
CUE_STOCK = 16
CUE_PRICE = 4.0
MAX_BREAK = 147
MAX_FRAME_SCORE = 200  # fouls can push a frame score past 147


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
    return (isinstance(v, list) and 2 <= len(v) <= 4
            and all(isinstance(p, str) and p.strip() for p in v)
            and len({p.strip().lower() for p in v}) == len(v))


def create_app():
    app = Flask(__name__)
    tables, bookings = {}, {}
    counters = {"table": 0, "booking": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    def overlaps(a_date, a_start, a_dur, b):
        return (a_date == b["date"] and a_start < b["start_hour"] + b["duration_hours"]
                and b["start_hour"] < a_start + a_dur)

    def view(t):
        return {**t, "bookings": sum(1 for b in bookings.values()
                                     if b["table_id"] == t["id"] and b["status"] == "confirmed")}

    def frame_wins(b):
        wins = {p: 0 for p in b["players"]}
        for f in b["frames"]:
            if f["winner"] is not None:
                wins[f["winner"]] += 1
        return wins

    @app.post("/tables")
    def create_table():
        data = request.get_json(silent=True) or {}
        if not isinstance(data.get("name"), str) or not data["name"].strip():
            return err("name is required", 400)
        price = data.get("price_per_hour")
        if not _is_num(price) or price <= 0:
            return err("price_per_hour must be positive", 400)
        if any(t["name"].lower() == data["name"].strip().lower()
               for t in tables.values()):
            return err("table already exists", 409)
        counters["table"] += 1
        t = {"id": counters["table"], "name": data["name"].strip(),
             "price_per_hour": round(float(price), 2)}
        tables[t["id"]] = t
        return jsonify(view(t)), 201

    @app.get("/tables")
    def list_tables():
        return jsonify({"tables": [view(t) for t in tables.values()]})

    @app.get("/tables/<int:table_id>")
    def get_table(table_id):
        t = tables.get(table_id)
        return jsonify(view(t)) if t else err("table not found", 404)

    @app.post("/bookings")
    def create_booking():
        data = request.get_json(silent=True) or {}
        tid = data.get("table_id")
        if not _is_int(tid):
            return err("table_id must be an integer", 400)
        table = tables.get(tid)
        if not table:
            return err("table not found", 404)
        if not _players(data.get("players")):
            return err("players must be 2-4 distinct names", 400)
        players = [p.strip() for p in data["players"]]
        if not _valid_date(data.get("date")):
            return err("date must be YYYY-MM-DD", 400)
        start, dur = data.get("start_hour"), data.get("duration_hours")
        if not _is_int(start) or not 0 <= start <= 23:
            return err("start_hour must be 0-23", 400)
        if not _is_int(dur) or not 1 <= dur <= 6:
            return err("duration_hours must be 1-6", 400)
        if start + dur > 23:
            return err("booking must finish by 23:00", 400)
        cues = data.get("cue_rentals", 0)
        if not _is_int(cues) or not 0 <= cues <= len(players):
            return err("cue_rentals must be 0 to the player count", 400)
        conf = [b for b in bookings.values() if b["status"] == "confirmed"]
        if any(b["table_id"] == tid and overlaps(data["date"], start, dur, b)
               for b in conf):
            return err("table already booked then", 409)
        busy = [b for b in conf if overlaps(data["date"], start, dur, b)]
        if sum(b["cue_rentals"] for b in busy) + cues > CUE_STOCK:
            return err("not enough cues in stock then", 409)
        counters["booking"] += 1
        total = table["price_per_hour"] * dur + cues * CUE_PRICE
        b = {"id": counters["booking"], "table_id": tid, "players": players,
             "date": data["date"], "start_hour": start, "duration_hours": dur,
             "cue_rentals": cues, "frames": [], "total": round(total, 2),
             "status": "confirmed"}
        bookings[b["id"]] = b
        return jsonify({**b, "frame_wins": frame_wins(b)}), 201

    @app.get("/bookings")
    def list_bookings():
        items = list(bookings.values())
        tid = request.args.get("table_id", type=int)
        if tid is not None:
            items = [b for b in items if b["table_id"] == tid]
        if request.args.get("date"):
            items = [b for b in items if b["date"] == request.args["date"]]
        items.sort(key=lambda b: (b["date"], b["start_hour"]))
        return jsonify({"bookings": [{**b, "frame_wins": frame_wins(b)}
                                     for b in items]})

    @app.get("/bookings/<int:booking_id>")
    def get_booking(booking_id):
        b = bookings.get(booking_id)
        if not b:
            return err("booking not found", 404)
        return jsonify({**b, "frame_wins": frame_wins(b)})

    @app.post("/bookings/<int:booking_id>/cancel")
    def cancel_booking(booking_id):
        b = bookings.get(booking_id)
        if not b:
            return err("booking not found", 404)
        if b["status"] == "cancelled":
            return err("booking already cancelled", 409)
        b["status"] = "cancelled"
        return jsonify({**b, "frame_wins": frame_wins(b)})

    @app.post("/bookings/<int:booking_id>/frames")
    def record_frame(booking_id):
        b = bookings.get(booking_id)
        if not b:
            return err("booking not found", 404)
        if b["status"] == "cancelled":
            return err("cannot record frames on a cancelled booking", 409)
        data = request.get_json(silent=True) or {}
        scores = data.get("scores")
        if not isinstance(scores, dict) or set(scores) != set(b["players"]):
            return err("scores must give a score for every player", 400)
        if any(not _is_int(v) or not 0 <= v <= MAX_FRAME_SCORE
               for v in scores.values()):
            return err(f"each score must be 0-{MAX_FRAME_SCORE}", 400)
        breaks = data.get("breaks", [])
        if not isinstance(breaks, list) or len(breaks) > 20:
            return err("breaks must be a list of at most 20 breaks", 400)
        for br in breaks:
            if not isinstance(br, dict) or br.get("player") not in b["players"]:
                return err("each break needs a player from the booking", 400)
            points = br.get("points")
            if not _is_int(points) or not 1 <= points <= MAX_BREAK:
                return err(f"a break must be 1-{MAX_BREAK}", 400)
            if points > scores[br["player"]]:
                return err("a break cannot exceed the player's frame score", 400)
        top = max(scores.values())
        leaders = [p for p, v in scores.items() if v == top]
        frame = {"number": len(b["frames"]) + 1, "scores": dict(scores),
                 "breaks": [{"player": br["player"], "points": br["points"]}
                            for br in breaks],
                 "highest_break": max((br["points"] for br in breaks), default=None),
                 "winner": leaders[0] if len(leaders) == 1 else None}
        b["frames"].append(frame)
        return jsonify({**frame, "frame_wins": frame_wins(b)}), 201

    @app.get("/bookings/<int:booking_id>/frames")
    def list_frames(booking_id):
        b = bookings.get(booking_id)
        if not b:
            return err("booking not found", 404)
        return jsonify({"frames": b["frames"], "frame_wins": frame_wins(b)})

    def summary():
        conf = [b for b in bookings.values() if b["status"] == "confirmed"]
        return {"total_revenue": round(sum(b["total"] for b in conf), 2),
                "bookings": len(conf), "tables": len(tables),
                "frames_played": sum(len(b["frames"]) for b in conf),
                "rental_revenue": round(sum(b["cue_rentals"] * CUE_PRICE
                                            for b in conf), 2),
                "by_table": {str(t["id"]): round(sum(b["total"] for b in conf
                                                     if b["table_id"] == t["id"]), 2)
                             for t in tables.values()}}

    @app.get("/revenue")
    def revenue():
        return jsonify(summary())

    @app.get("/summary")
    def summary_route():
        return jsonify(summary())

    return app
