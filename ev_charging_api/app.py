"""REST EV charging API built with Flask.

In-memory store, fresh for each app instance (nothing is written to
disk). All responses are JSON. Endpoints:

- ``POST /stations`` — create a station (``{"name": str, "location": str,
  "rate_per_kwh": positive number}``)
- ``GET /stations`` — list all stations
- ``GET /stations/<id>`` — fetch one station (with its connectors)
- ``POST /stations/<id>/connectors`` — add a connector (``{"type": str,
  "power_kw": positive number}``); starts ``available``
- ``GET /stations/<id>/availability`` — connector counts for a station
- ``POST /sessions`` — start a session (``{"station_id": int,
  "connector_id": int, "vehicle_id": str}``)
- ``GET /sessions`` — list all sessions
- ``GET /sessions/<id>`` — fetch one session
- ``POST /sessions/<id>/stop`` — stop a session (``{"kwh_delivered":
  positive number}``); bills ``kwh * rate_per_kwh`` and frees the
  connector

Stopping requires ``kwh_delivered``: the caller (charger / meter)
reports the energy actually delivered, so the API bills on measured
energy rather than estimating it from elapsed time.
"""
from datetime import datetime, timezone

from flask import Flask, jsonify, request


def create_app():
    """Return a Flask app with a fresh, empty in-memory charging store."""
    app = Flask(__name__)
    app.config["STATIONS"] = {}
    app.config["SESSIONS"] = {}
    app.config["NEXT_STATION_ID"] = 1
    app.config["NEXT_CONNECTOR_ID"] = 1
    app.config["NEXT_SESSION_ID"] = 1

    def _error(message, status):
        return jsonify({"error": message}), status

    def _is_positive_number(value):
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and value > 0
        )

    def _get_station(station_id):
        station = app.config["STATIONS"].get(station_id)
        if station is None:
            return None, _error(f"station {station_id} not found", 404)
        return station, None

    def _find_connector(station, connector_id):
        for connector in station["connectors"]:
            if connector["id"] == connector_id:
                return connector
        return None

    def _get_session(session_id):
        session = app.config["SESSIONS"].get(session_id)
        if session is None:
            return None, _error(f"session {session_id} not found", 404)
        return session, None

    @app.post("/stations")
    def create_station():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("request body must be a JSON object", 400)
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            return _error("name is required and must be a non-empty string", 400)
        location = data.get("location")
        if not isinstance(location, str) or not location.strip():
            return _error(
                "location is required and must be a non-empty string", 400
            )
        rate = data.get("rate_per_kwh")
        if not _is_positive_number(rate):
            return _error("rate_per_kwh must be a positive number", 400)
        station_id = app.config["NEXT_STATION_ID"]
        app.config["NEXT_STATION_ID"] += 1
        station = {
            "id": station_id,
            "name": name.strip(),
            "location": location.strip(),
            "rate_per_kwh": rate,
            "connectors": [],
        }
        app.config["STATIONS"][station_id] = station
        return jsonify(station), 201

    @app.get("/stations")
    def list_stations():
        stations = sorted(
            app.config["STATIONS"].values(), key=lambda s: s["id"]
        )
        return jsonify(stations)

    @app.get("/stations/<int:station_id>")
    def get_station(station_id):
        station, err = _get_station(station_id)
        if err is not None:
            return err
        return jsonify(station)

    @app.post("/stations/<int:station_id>/connectors")
    def add_connector(station_id):
        station, err = _get_station(station_id)
        if err is not None:
            return err
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("request body must be a JSON object", 400)
        conn_type = data.get("type")
        if not isinstance(conn_type, str) or not conn_type.strip():
            return _error("type is required and must be a non-empty string", 400)
        power_kw = data.get("power_kw")
        if not _is_positive_number(power_kw):
            return _error("power_kw must be a positive number", 400)
        connector_id = app.config["NEXT_CONNECTOR_ID"]
        app.config["NEXT_CONNECTOR_ID"] += 1
        connector = {
            "id": connector_id,
            "type": conn_type.strip(),
            "power_kw": power_kw,
            "status": "available",
        }
        station["connectors"].append(connector)
        return jsonify(connector), 201

    @app.get("/stations/<int:station_id>/availability")
    def station_availability(station_id):
        station, err = _get_station(station_id)
        if err is not None:
            return err
        connectors = station["connectors"]
        available = sum(c["status"] == "available" for c in connectors)
        return jsonify(
            {
                "station_id": station_id,
                "total_connectors": len(connectors),
                "available": available,
                "in_use": len(connectors) - available,
            }
        )

    @app.post("/sessions")
    def start_session():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("request body must be a JSON object", 400)
        station_id = data.get("station_id")
        connector_id = data.get("connector_id")
        vehicle_id = data.get("vehicle_id")
        if not isinstance(station_id, int) or isinstance(station_id, bool):
            return _error("station_id is required and must be an integer", 400)
        if not isinstance(connector_id, int) or isinstance(
            connector_id, bool
        ):
            return _error("connector_id is required and must be an integer", 400)
        if not isinstance(vehicle_id, str) or not vehicle_id.strip():
            return _error(
                "vehicle_id is required and must be a non-empty string", 400
            )
        station, err = _get_station(station_id)
        if err is not None:
            return err
        connector = _find_connector(station, connector_id)
        if connector is None:
            return _error(
                f"connector {connector_id} not found at station {station_id}",
                404,
            )
        if connector["status"] == "in_use":
            return _error(
                f"connector {connector_id} is already in use", 409
            )
        session_id = app.config["NEXT_SESSION_ID"]
        app.config["NEXT_SESSION_ID"] += 1
        session = {
            "id": session_id,
            "station_id": station_id,
            "connector_id": connector_id,
            "vehicle_id": vehicle_id.strip(),
            "status": "active",
            "start_time": datetime.now(timezone.utc).isoformat(),
            "end_time": None,
            "kwh_delivered": None,
            "cost": None,
        }
        app.config["SESSIONS"][session_id] = session
        connector["status"] = "in_use"
        return jsonify(session), 201

    @app.get("/sessions")
    def list_sessions():
        sessions = sorted(
            app.config["SESSIONS"].values(), key=lambda s: s["id"]
        )
        return jsonify(sessions)

    @app.get("/sessions/<int:session_id>")
    def get_session(session_id):
        session, err = _get_session(session_id)
        if err is not None:
            return err
        return jsonify(session)

    @app.post("/sessions/<int:session_id>/stop")
    def stop_session(session_id):
        session, err = _get_session(session_id)
        if err is not None:
            return err
        if session["status"] == "completed":
            return _error(f"session {session_id} is already completed", 400)
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("request body must be a JSON object", 400)
        kwh = data.get("kwh_delivered")
        if not _is_positive_number(kwh):
            return _error("kwh_delivered is required and must be a positive number", 400)
        station = app.config["STATIONS"][session["station_id"]]
        connector = _find_connector(station, session["connector_id"])
        session["kwh_delivered"] = kwh
        session["cost"] = round(kwh * station["rate_per_kwh"], 2)
        session["status"] = "completed"
        session["end_time"] = datetime.now(timezone.utc).isoformat()
        if connector is not None:
            connector["status"] = "available"
        return jsonify(session)

    @app.errorhandler(404)
    def handle_404(exc):
        return _error("route not found", 404)

    return app
