"""Kayak rental API: hourly hire, guided tours, seat-capacity checks.

In-memory store, fresh on every app start. Each kayak type has an hourly
rate, a fleet size and a seat count: a booking's participants may not
exceed seats x quantity, and a slot may not reserve more kayaks of a type
than the fleet holds. A guide adds 30% to the hire price. Revenue counts
completed (returned) rentals only.
"""
import re
from datetime import date

from flask import Flask, jsonify, request

# hourly rate, fleet size, seats per kayak
KAYAKS = {"single": (900, 8, 1), "tandem": (1400, 5, 2), "fishing": (1600, 3, 1)}
GUIDED_SURCHARGE = 0.30
MAX_HOURS = 6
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


def price_for(kayak_type, hours, quantity, guided):
    price = KAYAKS[kayak_type][0] * hours * quantity
    return round(price * (1 + GUIDED_SURCHARGE), 2) if guided else price


def create_app():
    app = Flask(__name__)
    rentals, counter = {}, {"id": 0}

    def reserved(kayak_type, day, time):
        return sum(r["quantity"] for r in rentals.values()
                   if r["kayak_type"] == kayak_type and r["date"] == day
                   and r["time"] == time and r["status"] != "cancelled")

    @app.get("/rates")
    def rates():
        return jsonify({
            "kayaks": {k: {"hourly_rate": v[0], "fleet": v[1], "seats": v[2]}
                       for k, v in KAYAKS.items()},
            "guided_surcharge": GUIDED_SURCHARGE, "max_hours": MAX_HOURS})

    @app.post("/rentals")
    def create_rental():
        data = _body()
        if data is None:
            return _err("JSON object body required")
        name, kayak = data.get("customer_name"), data.get("kayak_type")
        day, time = data.get("date"), data.get("time")
        hours, qty = data.get("hours", 1), data.get("quantity", 1)
        participants, guided = data.get("participants"), data.get("guided", False)
        if not isinstance(name, str) or not name.strip():
            return _err("customer_name must be a non-empty string")
        if kayak not in KAYAKS:
            return _err(f"kayak_type must be one of {sorted(KAYAKS)}")
        if not _valid_date(day):
            return _err("date must be a valid YYYY-MM-DD date")
        if not isinstance(time, str) or not _TIME.match(time):
            return _err("time must be HH:MM (24h)")
        if not _is_int(hours) or not 1 <= hours <= MAX_HOURS:
            return _err(f"hours must be an integer 1-{MAX_HOURS}")
        if not _is_int(qty) or qty < 1:
            return _err("quantity must be a positive integer")
        if not isinstance(guided, bool):
            return _err("guided must be true or false")
        seats = KAYAKS[kayak][2] * qty
        if participants is None:
            participants = seats
        if not _is_int(participants) or not 1 <= participants <= seats:
            return _err(f"participants must be an integer 1-{seats} for {qty} {kayak} kayak(s)")
        if reserved(kayak, day, time) + qty > KAYAKS[kayak][1]:
            return _err(f"only {KAYAKS[kayak][1] - reserved(kayak, day, time)} "
                        f"{kayak} kayak(s) left at that slot", 409)
        counter["id"] += 1
        rental = {"id": counter["id"], "customer_name": name.strip(),
                  "kayak_type": kayak, "date": day, "time": time,
                  "hours": hours, "quantity": qty, "participants": participants,
                  "guided": guided,
                  "price": price_for(kayak, hours, qty, guided),
                  "status": "booked"}
        rentals[rental["id"]] = rental
        return jsonify(rental), 201

    @app.get("/rentals")
    def list_rentals():
        items = list(rentals.values())
        for key in ("status", "kayak_type", "date"):
            if request.args.get(key):
                items = [r for r in items if str(r[key]) == request.args[key]]
        if request.args.get("guided") in ("true", "false"):
            want = request.args["guided"] == "true"
            items = [r for r in items if r["guided"] is want]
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

    @app.get("/revenue")
    def revenue():
        done = [r for r in rentals.values() if r["status"] == "completed"]
        return jsonify({"completed_rentals": len(done),
                        "total_revenue": sum(r["price"] for r in done),
                        "guided_tours": sum(1 for r in done if r["guided"]),
                        "participants": sum(r["participants"] for r in done)})

    return app
