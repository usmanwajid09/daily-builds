"""Bowling alley API: lanes, time-slot bookings, shoe rental, revenue."""
import re

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

PRICE_PER_GAME = 6.00   # per player per game
SHOE_RENTAL_PRICE = 3.50  # per pair


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def create_app():
    app = Flask(__name__)
    lanes, bookings = {}, {}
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
        lane = {"id": counters["lane"], "number": number,
                "lane_type": data.get("lane_type", "standard")}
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
        start_hour, games, players = data.get("start_hour"), data.get("games"), data.get("players")
        if not _is_int(start_hour) or not 0 <= start_hour <= 23:
            return err("start_hour must be 0-23", 400)
        if not _is_int(games) or not 1 <= games <= 5:
            return err("games must be 1-5", 400)
        if not _is_int(players) or not 1 <= players <= 6:
            return err("players must be 1-6", 400)
        if start_hour + games > 24:
            return err("booking runs past closing (midnight)", 400)
        shoe_rentals = data.get("shoe_rentals", players)
        if not _is_int(shoe_rentals) or not 0 <= shoe_rentals <= players:
            return err("shoe_rentals must be 0..players", 400)
        end_hour = start_hour + games  # one hour per game
        for b in bookings.values():
            if (b["lane_id"] == lane_id and b["date"] == date
                    and b["status"] == "confirmed"
                    and start_hour < b["end_hour"] and b["start_hour"] < end_hour):
                return err("lane already booked for that time slot", 409)
        game_cost = round(games * players * PRICE_PER_GAME, 2)
        shoe_cost = round(shoe_rentals * SHOE_RENTAL_PRICE, 2)
        counters["booking"] += 1
        booking = {"id": counters["booking"], "lane_id": lane_id,
                   "customer": customer.strip(), "date": date,
                   "start_hour": start_hour, "end_hour": end_hour,
                   "games": games, "players": players,
                   "shoe_rentals": shoe_rentals, "game_cost": game_cost,
                   "shoe_cost": shoe_cost, "total": round(game_cost + shoe_cost, 2),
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

    @app.get("/revenue")
    def revenue():
        active = [b for b in bookings.values() if b["status"] == "confirmed"]
        return jsonify({
            "bookings": len(active),
            "game_revenue": round(sum(b["game_cost"] for b in active), 2),
            "shoe_revenue": round(sum(b["shoe_cost"] for b in active), 2),
            "total_revenue": round(sum(b["total"] for b in active), 2),
        })

    return app


if __name__ == "__main__":
    create_app().run(debug=True)
