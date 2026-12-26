"""Paddleboard rental API: hourly board hire with a limited fleet.

In-memory store, fresh on every app start. Each board type has an hourly
rate and a fleet size; bookings for the same date+time slot cannot reserve
more boards of a type than the fleet holds. A refundable deposit is quoted
per board but is not revenue. Revenue counts completed rentals only.
"""
import re
from datetime import date

from flask import Flask, jsonify, request

RATES = {"inflatable": 800, "hard": 1200, "yoga": 1000, "race": 1800}  # per hour
FLEET = {"inflatable": 6, "hard": 4, "yoga": 3, "race": 2}
DEPOSIT_PER_BOARD = 5000
MAX_HOURS = 8
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIME = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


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


def price_for(board_type, hours, quantity):
    return RATES[board_type] * hours * quantity


def create_app():
    app = Flask(__name__)
    rentals, counter = {}, {"id": 0}

    def reserved(board_type, day, time, ignore_id=None):
        return sum(r["quantity"] for r in rentals.values()
                   if r["board_type"] == board_type and r["date"] == day
                   and r["time"] == time and r["status"] != "cancelled"
                   and r["id"] != ignore_id)

    @app.get("/rates")
    def rates():
        return jsonify({"hourly_rates": RATES, "fleet": FLEET,
                        "deposit_per_board": DEPOSIT_PER_BOARD, "max_hours": MAX_HOURS})

    @app.post("/rentals")
    def create_rental():
        data = _body()
        if data is None:
            return _err("JSON object body required")
        name, board = data.get("customer_name"), data.get("board_type")
        day, time = data.get("date"), data.get("time")
        hours, qty = data.get("hours", 1), data.get("quantity", 1)
        if not isinstance(name, str) or not name.strip():
            return _err("customer_name must be a non-empty string")
        if board not in RATES:
            return _err(f"board_type must be one of {sorted(RATES)}")
        if not _valid_date(day):
            return _err("date must be a valid YYYY-MM-DD date")
        if not isinstance(time, str) or not _TIME.match(time):
            return _err("time must be HH:MM (24h)")
        if not _is_int(hours) or not 1 <= hours <= MAX_HOURS:
            return _err(f"hours must be an integer 1-{MAX_HOURS}")
        if not _is_int(qty) or qty < 1:
            return _err("quantity must be a positive integer")
        if reserved(board, day, time) + qty > FLEET[board]:
            return _err(f"only {FLEET[board] - reserved(board, day, time)} "
                        f"{board} board(s) left at that slot", 409)
        counter["id"] += 1
        rental = {"id": counter["id"], "customer_name": name.strip(),
                  "board_type": board, "date": day, "time": time,
                  "hours": hours, "quantity": qty,
                  "price": price_for(board, hours, qty),
                  "deposit": DEPOSIT_PER_BOARD * qty, "status": "booked"}
        rentals[rental["id"]] = rental
        return jsonify(rental), 201

    @app.get("/rentals")
    def list_rentals():
        items = list(rentals.values())
        for key in ("status", "board_type", "date"):
            if request.args.get(key):
                items = [r for r in items if str(r[key]) == request.args[key]]
        return jsonify(items)

    @app.get("/rentals/<int:rental_id>")
    def get_rental(rental_id):
        rental = rentals.get(rental_id)
        return jsonify(rental) if rental else _err("rental not found", 404)

    def _transition(rental_id, action):
        rental = rentals.get(rental_id)
        if not rental:
            return _err("rental not found", 404)
        if rental["status"] != "booked":
            return _err(f"cannot {action} a {rental['status']} rental", 409)
        rental["status"] = "completed" if action == "complete" else "cancelled"
        return jsonify(rental)

    @app.post("/rentals/<int:rental_id>/complete")
    def complete_rental(rental_id):
        return _transition(rental_id, "complete")

    @app.post("/rentals/<int:rental_id>/cancel")
    def cancel_rental(rental_id):
        return _transition(rental_id, "cancel")

    @app.get("/availability")
    def availability():
        board, day, time = (request.args.get(k) for k in ("board_type", "date", "time"))
        if board not in RATES or not _valid_date(day) or not (time and _TIME.match(time)):
            return _err("board_type, valid date and HH:MM time are required")
        left = FLEET[board] - reserved(board, day, time)
        return jsonify({"board_type": board, "date": day, "time": time, "available": left})

    @app.get("/revenue")
    def revenue():
        done = [r for r in rentals.values() if r["status"] == "completed"]
        return jsonify({"completed_rentals": len(done),
                        "total_revenue": sum(r["price"] for r in done),
                        "boards_hired": sum(r["quantity"] for r in done)})

    return app
