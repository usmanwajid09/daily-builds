"""Pet grooming API (Flask, in-memory): groomers and appointments.

Service price = base price x pet-size multiplier (small 1.0,
medium 1.25, large 1.5). Endpoints: POST/GET /groomers,
GET /groomers/<id>, GET /pricing, POST/GET /appointments
(?groomer_id=&date=&status=), GET /appointments/<id>,
POST /appointments/<id>/cancel|complete. A groomer cannot have two
overlapping scheduled appointments on the same date.
"""
from datetime import datetime

from flask import Flask, jsonify, request

SERVICES = {  # name: (base price, default duration minutes)
    "bath": (20.0, 45),
    "haircut": (35.0, 60),
    "full_groom": (55.0, 90),
    "nail_trim": (15.0, 20),
}
SIZE_MULTIPLIERS = {"small": 1.0, "medium": 1.25, "large": 1.5}


def price_for(service, pet_size):
    """Return the price for a service/pet size, or None if unknown."""
    if service not in SERVICES or pet_size not in SIZE_MULTIPLIERS:
        return None
    return round(SERVICES[service][0] * SIZE_MULTIPLIERS[pet_size], 2)


def _parse_date(value):
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except (TypeError, ValueError):
        return None


def _parse_time(value):
    try:
        parsed = datetime.strptime(value, "%H:%M")
    except (TypeError, ValueError):
        return None
    return parsed.hour * 60 + parsed.minute


def create_app():
    app = Flask(__name__)
    app.config.update(GROOMERS={}, APPOINTMENTS={},
                      NEXT_GROOMER_ID=1, NEXT_APPOINTMENT_ID=1)

    def err(msg, status):
        return jsonify({"error": msg}), status

    def body():
        data = request.get_json(silent=True)
        return data if isinstance(data, dict) else None

    def get_groomer(gid):
        item = app.config["GROOMERS"].get(gid)
        return (item, None) if item else (None, err(f"groomer {gid} not found", 404))

    def get_appointment(aid):
        item = app.config["APPOINTMENTS"].get(aid)
        return (item, None) if item else (None, err(f"appointment {aid} not found", 404))

    @app.post("/groomers")
    def create_groomer():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            return err("name is required and must be a non-empty string", 400)
        name = name.strip()
        if any(g["name"].lower() == name.lower() for g in app.config["GROOMERS"].values()):
            return err(f"groomer '{name}' already exists", 409)
        gid = app.config["NEXT_GROOMER_ID"]
        app.config["NEXT_GROOMER_ID"] += 1
        groomer = {"id": gid, "name": name}
        app.config["GROOMERS"][gid] = groomer
        return jsonify(dict(groomer)), 201

    @app.get("/groomers")
    def list_groomers():
        return jsonify([dict(g) for g in sorted(app.config["GROOMERS"].values(),
                                                key=lambda g: g["id"])])

    @app.get("/groomers/<int:groomer_id>")
    def fetch_groomer(groomer_id):
        groomer, failure = get_groomer(groomer_id)
        return failure or jsonify(dict(groomer))

    @app.get("/pricing")
    def pricing():
        return jsonify({service: {size: price_for(service, size) for size in SIZE_MULTIPLIERS}
                        for service in SERVICES})

    @app.post("/appointments")
    def create_appointment():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        for field in ("pet_name", "owner_name"):
            if not isinstance(data.get(field), str) or not data[field].strip():
                return err(f"{field} is required and must be a non-empty string", 400)
        service, pet_size = data.get("service"), data.get("pet_size")
        if service not in SERVICES:
            return err(f"service must be one of {sorted(SERVICES)}", 400)
        if pet_size not in SIZE_MULTIPLIERS:
            return err(f"pet_size must be one of {sorted(SIZE_MULTIPLIERS)}", 400)
        groomer_id = data.get("groomer_id")
        if not isinstance(groomer_id, int) or isinstance(groomer_id, bool):
            return err("groomer_id is required and must be an integer", 400)
        date = data.get("date")
        if _parse_date(date) is None:
            return err("date is required and must be YYYY-MM-DD", 400)
        start = _parse_time(data.get("time"))
        if start is None:
            return err("time is required and must be HH:MM (24-hour)", 400)
        duration = data.get("duration_minutes", SERVICES[service][1])
        if not isinstance(duration, int) or isinstance(duration, bool) or not 10 <= duration <= 240:
            return err("duration_minutes must be an integer between 10 and 240", 400)
        if start + duration > 24 * 60:
            return err("appointment must end before midnight", 400)
        _, failure = get_groomer(groomer_id)
        if failure:
            return failure
        end = start + duration
        for other in app.config["APPOINTMENTS"].values():
            if (other["groomer_id"] == groomer_id and other["date"] == date
                    and other["status"] == "scheduled"):
                o_start = _parse_time(other["time"])
                if start < o_start + other["duration_minutes"] and o_start < end:
                    return err("groomer already has an appointment overlapping this slot", 409)
        aid = app.config["NEXT_APPOINTMENT_ID"]
        app.config["NEXT_APPOINTMENT_ID"] += 1
        appt = {"id": aid, "pet_name": data["pet_name"].strip(),
                "owner_name": data["owner_name"].strip(), "pet_size": pet_size,
                "service": service, "groomer_id": groomer_id, "date": date,
                "time": data["time"], "duration_minutes": duration,
                "price": price_for(service, pet_size), "status": "scheduled"}
        app.config["APPOINTMENTS"][aid] = appt
        return jsonify(dict(appt)), 201

    @app.get("/appointments")
    def list_appointments():
        items = sorted(app.config["APPOINTMENTS"].values(), key=lambda a: a["id"])
        raw = request.args.get("groomer_id")
        if raw is not None:
            try:
                gid = int(raw)
            except ValueError:
                return err("groomer_id must be an integer", 400)
            items = [a for a in items if a["groomer_id"] == gid]
        for field in ("date", "status"):
            value = request.args.get(field)
            if value is not None:
                if field == "status" and value not in ("scheduled", "cancelled", "completed"):
                    return err("status must be scheduled, cancelled or completed", 400)
                items = [a for a in items if a[field] == value]
        return jsonify([dict(a) for a in items])

    @app.get("/appointments/<int:appointment_id>")
    def fetch_appointment(appointment_id):
        appt, failure = get_appointment(appointment_id)
        return failure or jsonify(dict(appt))

    def _transition(appointment_id, new_status):
        appt, failure = get_appointment(appointment_id)
        if failure:
            return failure
        if appt["status"] != "scheduled":
            return err(f"cannot mark a {appt['status']} appointment as {new_status}", 409)
        appt["status"] = new_status
        return jsonify(dict(appt))

    @app.post("/appointments/<int:appointment_id>/cancel")
    def cancel_appointment(appointment_id):
        return _transition(appointment_id, "cancelled")

    @app.post("/appointments/<int:appointment_id>/complete")
    def complete_appointment(appointment_id):
        return _transition(appointment_id, "completed")

    return app
