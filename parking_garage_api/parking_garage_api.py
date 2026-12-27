"""Parking garage API.

Spots come in three types (standard / EV / accessible), each with its
own hourly rate and daily cap. Entry issues a ticket; exit bills by the
started hour, capped per 24-hour block. A plate can only hold one
active ticket, and a full section rejects new entries.
"""
import math
from datetime import datetime

from flask import Flask, jsonify, request

SPOT_TYPES = {
    "standard": {"capacity": 20, "hourly_rate": 3.0, "daily_cap": 24.0},
    "ev": {"capacity": 5, "hourly_rate": 4.5, "daily_cap": 36.0},
    "accessible": {"capacity": 3, "hourly_rate": 2.0, "daily_cap": 16.0},
}


def _err(message, status=400):
    return jsonify({"error": message}), status


def _parse_time(raw):
    try:
        return datetime.fromisoformat(raw)
    except (TypeError, ValueError):
        return None


def charge_for(spot_type, entry, exit_):
    """Bill started hours, with the daily cap applied per 24h block."""
    spec = SPOT_TYPES[spot_type]
    total_hours = max(1, math.ceil((exit_ - entry).total_seconds() / 3600))
    full_days, rem_hours = divmod(total_hours, 24)
    charge = full_days * spec["daily_cap"] + min(
        rem_hours * spec["hourly_rate"], spec["daily_cap"])
    return total_hours, round(charge, 2)


def create_app():
    app = Flask(__name__)
    store = {"tickets": {}, "next_id": 1}

    def active():
        return [t for t in store["tickets"].values() if t["status"] == "active"]

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    @app.get("/rates")
    def rates():
        return jsonify({"spot_types": SPOT_TYPES})

    @app.post("/tickets/entry")
    def entry():
        data = request.get_json(silent=True) or {}
        plate = data.get("plate")
        spot_type = data.get("spot_type", "standard")
        entry_time = _parse_time(data.get("entry_time")) \
            if data.get("entry_time") else datetime.now()
        if not isinstance(plate, str) or not plate.strip():
            return _err("plate is required")
        if spot_type not in SPOT_TYPES:
            return _err(f"spot_type must be one of {sorted(SPOT_TYPES)}")
        if entry_time is None:
            return _err("entry_time must be ISO format")
        plate = plate.strip().upper()
        if any(t["plate"] == plate for t in active()):
            return _err("plate already has an active ticket", 409)
        used = sum(1 for t in active() if t["spot_type"] == spot_type)
        if used >= SPOT_TYPES[spot_type]["capacity"]:
            return _err(f"no {spot_type} spots available", 409)
        ticket = {"id": store["next_id"], "plate": plate,
                  "spot_type": spot_type, "entry_time": entry_time.isoformat(),
                  "exit_time": None, "hours_billed": None, "charge": None,
                  "status": "active"}
        store["tickets"][ticket["id"]] = ticket
        store["next_id"] += 1
        return jsonify(ticket), 201

    @app.post("/tickets/<int:ticket_id>/exit")
    def exit_ticket(ticket_id):
        ticket = store["tickets"].get(ticket_id)
        if ticket is None:
            return _err("ticket not found", 404)
        if ticket["status"] != "active":
            return _err("ticket already closed", 409)
        data = request.get_json(silent=True) or {}
        exit_time = _parse_time(data.get("exit_time")) \
            if data.get("exit_time") else datetime.now()
        if exit_time is None:
            return _err("exit_time must be ISO format")
        entry_time = datetime.fromisoformat(ticket["entry_time"])
        if exit_time < entry_time:
            return _err("exit_time is before entry_time")
        hours, charge = charge_for(ticket["spot_type"], entry_time, exit_time)
        ticket.update(exit_time=exit_time.isoformat(), hours_billed=hours,
                      charge=charge, status="closed")
        return jsonify(ticket)

    @app.get("/tickets/<int:ticket_id>")
    def get_ticket(ticket_id):
        ticket = store["tickets"].get(ticket_id)
        if ticket is None:
            return _err("ticket not found", 404)
        return jsonify(ticket)

    @app.get("/tickets")
    def list_tickets():
        tickets = list(store["tickets"].values())
        status = request.args.get("status")
        if status:
            tickets = [t for t in tickets if t["status"] == status]
        return jsonify({"tickets": tickets})

    @app.get("/occupancy")
    def occupancy():
        result = {}
        for spot_type, spec in SPOT_TYPES.items():
            used = sum(1 for t in active() if t["spot_type"] == spot_type)
            result[spot_type] = {"capacity": spec["capacity"], "occupied": used,
                                 "available": spec["capacity"] - used}
        return jsonify({"occupancy": result,
                        "total_occupied": len(active()),
                        "total_capacity": sum(s["capacity"]
                                              for s in SPOT_TYPES.values())})

    @app.get("/summary")
    def summary():
        tickets = list(store["tickets"].values())
        closed = [t for t in tickets if t["status"] == "closed"]
        by_type = {}
        for t in closed:
            by_type[t["spot_type"]] = round(
                by_type.get(t["spot_type"], 0.0) + t["charge"], 2)
        return jsonify({
            "total_tickets": len(tickets),
            "active": len(active()),
            "closed": len(closed),
            "revenue": round(sum(t["charge"] for t in closed), 2),
            "revenue_by_spot_type": by_type,
        })

    return app


if __name__ == "__main__":
    create_app().run(debug=True)
