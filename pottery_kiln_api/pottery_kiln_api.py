"""Pottery kiln API: shared kiln firings booked by the shelf.

In-memory store, fresh on every app start. One kiln fires once a day, so
all bookings for a date must be the same firing type (bisque/glaze/raku)
and together use at most the kiln's shelves. Price is per shelf by firing
type; pieces are recorded for the studio's loading plan. Revenue counts
completed firings only.
"""
import re
from datetime import date

from flask import Flask, jsonify, request

PRICE_PER_SHELF = {"bisque": 1500, "glaze": 2000, "raku": 3500}
KILN_SHELVES = 6
MAX_PIECES_PER_SHELF = 12
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _err(message, status=400):
    return jsonify({"error": message}), status


def _body():
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else None


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _valid_date(v):
    if not isinstance(v, str) or not _DATE.match(v):
        return False
    try:
        date.fromisoformat(v)
    except ValueError:
        return False
    return True


def price_for(firing_type, shelves):
    return PRICE_PER_SHELF[firing_type] * shelves


def create_app():
    app = Flask(__name__)
    bookings, counter = {}, {"id": 0}

    def active_on(day):
        return [b for b in bookings.values()
                if b["date"] == day and b["status"] != "cancelled"]

    @app.get("/prices")
    def prices():
        return jsonify({"price_per_shelf": PRICE_PER_SHELF,
                        "kiln_shelves": KILN_SHELVES,
                        "max_pieces_per_shelf": MAX_PIECES_PER_SHELF})

    @app.post("/firings")
    def create_firing():
        data = _body()
        if data is None:
            return _err("JSON object body required")
        name, firing = data.get("customer_name"), data.get("firing_type")
        day, shelves, pieces = data.get("date"), data.get("shelves", 1), data.get("pieces")
        if not isinstance(name, str) or not name.strip():
            return _err("customer_name must be a non-empty string")
        if firing not in PRICE_PER_SHELF:
            return _err(f"firing_type must be one of {sorted(PRICE_PER_SHELF)}")
        if not _valid_date(day):
            return _err("date must be a valid YYYY-MM-DD date")
        if not _is_int(shelves) or not 1 <= shelves <= KILN_SHELVES:
            return _err(f"shelves must be an integer 1-{KILN_SHELVES}")
        if pieces is not None and (not _is_int(pieces)
                                   or not 1 <= pieces <= MAX_PIECES_PER_SHELF * shelves):
            return _err(f"pieces must be an integer 1-{MAX_PIECES_PER_SHELF * shelves} "
                        f"for {shelves} shelf/shelves")
        todays = active_on(day)
        if todays and todays[0]["firing_type"] != firing:
            return _err(f"{day} is a {todays[0]['firing_type']} firing; "
                        f"the kiln fires one type per day", 409)
        used = sum(b["shelves"] for b in todays)
        if used + shelves > KILN_SHELVES:
            return _err(f"only {KILN_SHELVES - used} shelf/shelves left on {day}", 409)
        counter["id"] += 1
        booking = {"id": counter["id"], "customer_name": name.strip(),
                   "firing_type": firing, "date": day, "shelves": shelves,
                   "pieces": pieces, "price": price_for(firing, shelves),
                   "status": "booked"}
        bookings[booking["id"]] = booking
        return jsonify(booking), 201

    @app.get("/firings")
    def list_firings():
        items = list(bookings.values())
        for key in ("status", "firing_type", "date"):
            if request.args.get(key):
                items = [b for b in items if str(b[key]) == request.args[key]]
        return jsonify(items)

    @app.get("/firings/<int:booking_id>")
    def get_firing(booking_id):
        booking = bookings.get(booking_id)
        return jsonify(booking) if booking else _err("firing not found", 404)

    @app.get("/schedule/<day>")
    def schedule(day):
        if not _valid_date(day):
            return _err("date must be a valid YYYY-MM-DD date")
        todays = active_on(day)
        used = sum(b["shelves"] for b in todays)
        return jsonify({"date": day,
                        "firing_type": todays[0]["firing_type"] if todays else None,
                        "shelves_used": used, "shelves_free": KILN_SHELVES - used,
                        "bookings": len(todays)})

    def _transition(booking_id, action):
        booking = bookings.get(booking_id)
        if not booking:
            return _err("firing not found", 404)
        if booking["status"] != "booked":
            return _err(f"cannot {action} a {booking['status']} firing", 409)
        booking["status"] = "completed" if action == "complete" else "cancelled"
        return jsonify(booking)

    @app.post("/firings/<int:booking_id>/complete")
    def complete_firing(booking_id):
        return _transition(booking_id, "complete")

    @app.post("/firings/<int:booking_id>/cancel")
    def cancel_firing(booking_id):
        return _transition(booking_id, "cancel")

    @app.get("/revenue")
    def revenue():
        done = [b for b in bookings.values() if b["status"] == "completed"]
        by_type = {t: sum(b["price"] for b in done if b["firing_type"] == t)
                   for t in PRICE_PER_SHELF}
        return jsonify({"completed_firings": len(done),
                        "total_revenue": sum(b["price"] for b in done),
                        "shelves_fired": sum(b["shelves"] for b in done),
                        "revenue_by_type": by_type})

    return app
