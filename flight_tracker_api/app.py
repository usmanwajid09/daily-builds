"""Mock flight status tracker API built with Flask.

In-memory store, fresh for each app instance (nothing is written to
disk). All responses are JSON. Endpoints:

- ``POST /flights`` — add a flight
  (``{"flight_number": str, "airline": str, "origin": str,
  "destination": str, "departure": "YYYY-MM-DDTHH:MM",
  "arrival": "YYYY-MM-DDTHH:MM", "status": str?,
  "delay_minutes": int?}``)
- ``GET /flights`` — list/search flights; filters: ``flight_number``,
  ``airline``, ``origin``, ``destination``, ``status`` (a route
  search is origin + destination)
- ``GET /flights/<id>`` — one flight
- ``PATCH /flights/<id>/status`` — update status and delay
  (``{"status": str, "delay_minutes": int?}``)
- ``DELETE /flights/<id>`` — remove a flight
- ``GET /stats/airlines`` — per-airline flight counts and on-time %

Statuses: scheduled, on_time, delayed, departed, arrived, cancelled.
A flight counts as on time when its status is on_time, departed or
arrived and its delay is 15 minutes or less.
"""
from datetime import datetime

from flask import Flask, jsonify, request

STATUSES = ["scheduled", "on_time", "delayed", "departed", "arrived", "cancelled"]
ON_TIME_STATUSES = {"on_time", "departed", "arrived"}


def _parse_dt(text):
    try:
        return datetime.fromisoformat(text)
    except (ValueError, TypeError):
        return None


def create_app():
    """Return a Flask app with a fresh, empty in-memory flight store."""
    app = Flask(__name__)
    app.config["FLIGHTS"] = {}  # id -> flight dict
    app.config["NEXT_ID"] = 1

    def _error(message, status):
        return jsonify({"error": message}), status

    def _is_on_time(flight):
        return flight["status"] in ON_TIME_STATUSES and flight["delay_minutes"] <= 15

    def _view(flight):
        view = dict(flight)
        view["on_time"] = _is_on_time(flight)
        return view

    @app.post("/flights")
    def create_flight():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("Request body must be a JSON object", 400)
        for field in ("flight_number", "airline", "origin", "destination"):
            if not isinstance(data.get(field), str) or not data[field].strip():
                return _error(f"{field} is required and must be a non-empty string", 400)
        departure = _parse_dt(data.get("departure"))
        arrival = _parse_dt(data.get("arrival"))
        if departure is None:
            return _error("departure is required and must be an ISO datetime", 400)
        if arrival is None:
            return _error("arrival is required and must be an ISO datetime", 400)
        if arrival <= departure:
            return _error("arrival must be after departure", 400)
        status = data.get("status", "scheduled")
        if status not in STATUSES:
            return _error(f"unknown status {status!r}; use one of {STATUSES}", 400)
        delay = data.get("delay_minutes", 0)
        if not isinstance(delay, int) or isinstance(delay, bool) or delay < 0:
            return _error("delay_minutes must be a non-negative integer", 400)
        flight_id = app.config["NEXT_ID"]
        app.config["NEXT_ID"] += 1
        flight = {
            "id": flight_id,
            "flight_number": data["flight_number"].strip().upper(),
            "airline": data["airline"].strip(),
            "origin": data["origin"].strip().upper(),
            "destination": data["destination"].strip().upper(),
            "departure": data["departure"],
            "arrival": data["arrival"],
            "status": status,
            "delay_minutes": delay,
        }
        app.config["FLIGHTS"][flight_id] = flight
        return jsonify(_view(flight)), 201

    @app.get("/flights")
    def list_flights():
        flights = list(app.config["FLIGHTS"].values())
        for field in ("flight_number", "airline", "origin", "destination", "status"):
            value = request.args.get(field)
            if value:
                flights = [
                    f for f in flights
                    if str(f[field]).lower() == value.strip().lower()
                ]
        flights.sort(key=lambda f: f["departure"])
        return jsonify([_view(f) for f in flights])

    @app.get("/flights/<int:flight_id>")
    def get_flight(flight_id):
        flight = app.config["FLIGHTS"].get(flight_id)
        if flight is None:
            return _error(f"flight {flight_id} not found", 404)
        return jsonify(_view(flight))

    @app.patch("/flights/<int:flight_id>/status")
    def update_flight_status(flight_id):
        flight = app.config["FLIGHTS"].get(flight_id)
        if flight is None:
            return _error(f"flight {flight_id} not found", 404)
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("Request body must be a JSON object", 400)
        status = data.get("status")
        if status is not None:
            if status not in STATUSES:
                return _error(f"unknown status {status!r}; use one of {STATUSES}", 400)
            flight["status"] = status
        if "delay_minutes" in data:
            delay = data["delay_minutes"]
            if not isinstance(delay, int) or isinstance(delay, bool) or delay < 0:
                return _error("delay_minutes must be a non-negative integer", 400)
            flight["delay_minutes"] = delay
        return jsonify(_view(flight))

    @app.delete("/flights/<int:flight_id>")
    def delete_flight(flight_id):
        if flight_id not in app.config["FLIGHTS"]:
            return _error(f"flight {flight_id} not found", 404)
        del app.config["FLIGHTS"][flight_id]
        return jsonify({"deleted": flight_id})

    @app.get("/stats/airlines")
    def airline_stats():
        stats = {}
        for flight in app.config["FLIGHTS"].values():
            entry = stats.setdefault(flight["airline"], {"flights": 0, "on_time": 0})
            entry["flights"] += 1
            if _is_on_time(flight):
                entry["on_time"] += 1
        result = [
            {
                "airline": airline,
                "flights": entry["flights"],
                "on_time": entry["on_time"],
                "on_time_pct": round(entry["on_time"] / entry["flights"] * 100, 1),
            }
            for airline, entry in sorted(stats.items())
        ]
        return jsonify(result)

    return app
