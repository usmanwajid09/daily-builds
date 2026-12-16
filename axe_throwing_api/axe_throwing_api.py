"""Axe throwing API: lanes, bookings, scoring rounds, leaderboard."""
import re

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
PRICE_PER_PLAYER_HOUR = 20.00
# Standard target rings 0-6, plus 8 for a called killshot.
VALID_SCORES = (0, 1, 2, 3, 4, 5, 6, 8)
THROWS_PER_ROUND = 5


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def create_app():
    app = Flask(__name__)
    lanes, bookings, throws = {}, {}, []
    counters = {"lane": 0, "booking": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    @app.post("/lanes")
    def create_lane():
        data = request.get_json(silent=True) or {}
        number = data.get("number")
        if not _is_int(number) or number < 1:
            return err("number must be a positive integer", 400)
        if any(l["number"] == number for l in lanes.values()):
            return err("lane number already exists", 409)
        counters["lane"] += 1
        lane = {"id": counters["lane"], "number": number}
        lanes[lane["id"]] = lane
        return jsonify(lane), 201

    @app.get("/lanes")
    def list_lanes():
        return jsonify({"lanes": list(lanes.values())})

    @app.get("/lanes/<int:lane_id>")
    def get_lane(lane_id):
        lane = lanes.get(lane_id)
        if not lane:
            return err("lane not found", 404)
        return jsonify(lane)

    @app.post("/bookings")
    def create_booking():
        data = request.get_json(silent=True) or {}
        lane_id = data.get("lane_id")
        if not _is_int(lane_id):
            return err("lane_id must be an integer", 400)
        if lane_id not in lanes:
            return err("lane not found", 404)
        customer = data.get("customer")
        if not isinstance(customer, str) or not customer.strip():
            return err("customer is required", 400)
        date = data.get("date")
        if not isinstance(date, str) or not DATE_RE.match(date):
            return err("date must be YYYY-MM-DD", 400)
        start_hour, hours, players = (data.get("start_hour"), data.get("hours", 1),
                                      data.get("players"))
        if not _is_int(start_hour) or not 0 <= start_hour <= 23:
            return err("start_hour must be 0-23", 400)
        if not _is_int(hours) or not 1 <= hours <= 3:
            return err("hours must be 1-3", 400)
        if start_hour + hours > 24:
            return err("booking runs past closing (midnight)", 400)
        if not _is_int(players) or not 1 <= players <= 6:
            return err("players must be 1-6 per lane", 400)
        end_hour = start_hour + hours
        for b in bookings.values():
            if (b["lane_id"] == lane_id and b["date"] == date
                    and b["status"] == "confirmed"
                    and start_hour < b["end_hour"] and b["start_hour"] < end_hour):
                return err("lane already booked for that time slot", 409)
        counters["booking"] += 1
        booking = {"id": counters["booking"], "lane_id": lane_id,
                   "customer": customer.strip(), "date": date,
                   "start_hour": start_hour, "end_hour": end_hour,
                   "hours": hours, "players": players,
                   "total": round(players * hours * PRICE_PER_PLAYER_HOUR, 2),
                   "status": "confirmed"}
        bookings[booking["id"]] = booking
        return jsonify(booking), 201

    @app.get("/bookings")
    def list_bookings():
        items = list(bookings.values())
        date = request.args.get("date")
        if date:
            items = [b for b in items if b["date"] == date]
        return jsonify({"bookings": items})

    @app.get("/bookings/<int:booking_id>")
    def get_booking(booking_id):
        booking = bookings.get(booking_id)
        if not booking:
            return err("booking not found", 404)
        return jsonify(booking)

    @app.post("/bookings/<int:booking_id>/cancel")
    def cancel_booking(booking_id):
        booking = bookings.get(booking_id)
        if not booking:
            return err("booking not found", 404)
        if booking["status"] == "cancelled":
            return err("booking already cancelled", 409)
        booking["status"] = "cancelled"
        return jsonify(booking)

    @app.post("/bookings/<int:booking_id>/throws")
    def record_throw(booking_id):
        booking = bookings.get(booking_id)
        if not booking:
            return err("booking not found", 404)
        if booking["status"] != "confirmed":
            return err("cannot record throws for a cancelled booking", 409)
        data = request.get_json(silent=True) or {}
        player, score = data.get("player"), data.get("score")
        if not isinstance(player, str) or not player.strip():
            return err("player is required", 400)
        if not _is_int(score) or score not in VALID_SCORES:
            return err("score must be one of 0,1,2,3,4,5,6,8 (killshot)", 400)
        own = [t for t in throws if t["booking_id"] == booking_id
               and t["player"] == player.strip()]
        throw = {"booking_id": booking_id, "player": player.strip(),
                 "score": score,
                 "round": len(own) // THROWS_PER_ROUND + 1,
                 "throw_number": len(own) + 1}
        throws.append(throw)
        return jsonify(throw), 201

    def standings(rows):
        totals = {}
        for t in rows:
            entry = totals.setdefault(t["player"], {"player": t["player"],
                                                    "total": 0, "throws": 0,
                                                    "bullseyes": 0,
                                                    "killshots": 0})
            entry["total"] += t["score"]
            entry["throws"] += 1
            entry["bullseyes"] += 1 if t["score"] == 6 else 0
            entry["killshots"] += 1 if t["score"] == 8 else 0
        return sorted(totals.values(), key=lambda e: (-e["total"], e["player"]))

    @app.get("/bookings/<int:booking_id>/scoreboard")
    def scoreboard(booking_id):
        if booking_id not in bookings:
            return err("booking not found", 404)
        rows = [t for t in throws if t["booking_id"] == booking_id]
        ranked = standings(rows)
        return jsonify({"booking_id": booking_id, "standings": ranked,
                        "leader": ranked[0]["player"] if ranked else None})

    @app.get("/leaderboard")
    def leaderboard():
        return jsonify({"leaderboard": standings(throws)[:10]})

    @app.get("/revenue")
    def revenue():
        active = [b for b in bookings.values() if b["status"] == "confirmed"]
        return jsonify({"bookings": len(active), "throws_recorded": len(throws),
                        "total_revenue": round(sum(b["total"] for b in active), 2)})

    return app


if __name__ == "__main__":
    create_app().run(debug=True)
