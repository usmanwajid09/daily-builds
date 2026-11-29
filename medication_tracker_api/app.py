"""Flask medication tracker API.

In-memory store, fresh for each app instance (nothing is written to
disk). All responses are JSON. Endpoints:

- ``POST /medications`` — add a medication (``{"name": str,
  "dosage": str, "frequency_per_day": int >= 1,
  "times": ["HH:MM", ...]?}``). When ``times`` is given it must list
  exactly ``frequency_per_day`` valid times.
- ``GET /medications`` — list medications
- ``GET /medications/<id>`` — fetch one medication
- ``PUT /medications/<id>`` — update name / dosage / frequency / times
- ``DELETE /medications/<id>`` — delete a medication (and its dose log)
- ``POST /medications/<id>/doses`` — log a dose (``{"date":
  "YYYY-MM-DD"?, "time": "HH:MM"?, "taken": bool?}``; defaults are
  today, the current time, taken=true)
- ``GET /medications/<id>/doses`` — list logged doses; ``?date=`` filter
- ``GET /medications/<id>/adherence`` — adherence over a date range
  (``?start=YYYY-MM-DD&end=YYYY-MM-DD``, default the last 7 days
  including today): expected doses, taken doses, missed doses and
  adherence percentage
- ``GET /missed`` — missed doses over the last ``?days=`` days (default
  7): one entry per medication per day with doses still outstanding
- ``GET /stats`` — medication count, doses logged, overall adherence
  over the last 7 days

A medication is ``{"id": int, "name": str, "dosage": str,
"frequency_per_day": int, "times": [str]}``. A dose is
``{"id": int, "medication_id": int, "date": str, "time": str,
"taken": bool}``.
"""
from datetime import date, datetime, time, timedelta

from flask import Flask, jsonify, request


def _parse_date(value):
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except (TypeError, ValueError):
        return None


def _parse_time(value):
    try:
        return datetime.strptime(value, "%H:%M").time()
    except (TypeError, ValueError):
        return None


def create_app():
    """Return a Flask app with a fresh, empty in-memory medication store."""
    app = Flask(__name__)
    state = {"medications": {}, "doses": {}, "next_med": 1, "next_dose": 1}

    def error(message, code):
        return jsonify({"error": message}), code

    def _validate_times(times, frequency):
        if times is None:
            return None
        if not isinstance(times, list) or not times:
            return "times must be a non-empty list of HH:MM strings"
        if len(times) != frequency:
            return ("times must list exactly frequency_per_day times "
                    f"({frequency} expected, got {len(times)})")
        for value in times:
            if _parse_time(value) is None:
                return f"time {value!r} is not a valid HH:MM time"
        return None

    def _medication_payload(data, existing=None):
        name = data.get("name", existing["name"] if existing else None)
        dosage = data.get("dosage", existing["dosage"] if existing else None)
        frequency = data.get("frequency_per_day",
                             existing["frequency_per_day"] if existing else None)
        times = data.get("times", existing["times"] if existing else None)
        if not isinstance(name, str) or not name.strip():
            return None, "name is required and must be a non-empty string"
        if not isinstance(dosage, str) or not dosage.strip():
            return None, "dosage is required and must be a non-empty string"
        if (not isinstance(frequency, int) or isinstance(frequency, bool)
                or frequency < 1 or frequency > 24):
            return None, "frequency_per_day is required and must be an integer from 1 to 24"
        times_error = _validate_times(times, frequency)
        if times_error:
            return None, times_error
        return {"name": name.strip(), "dosage": dosage.strip(),
                "frequency_per_day": frequency,
                "times": list(times) if times is not None else []}, None

    def _adherence(med, start, end):
        days = (end - start).days + 1
        expected = med["frequency_per_day"] * days
        taken = sum(
            1 for dose in state["doses"].values()
            if dose["medication_id"] == med["id"] and dose["taken"]
            and start.isoformat() <= dose["date"] <= end.isoformat())
        missed = max(0, expected - taken)
        percent = round(100.0 * taken / expected, 1) if expected else 100.0
        return {"medication_id": med["id"], "medication_name": med["name"],
                "start": start.isoformat(), "end": end.isoformat(),
                "expected_doses": expected, "taken_doses": taken,
                "missed_doses": missed, "adherence_percent": percent}

    @app.route("/medications", methods=["POST"])
    def add_medication():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return error("JSON body required", 400)
        payload, problem = _medication_payload(data)
        if problem:
            return error(problem, 400)
        med = {"id": state["next_med"], **payload}
        state["medications"][med["id"]] = med
        state["next_med"] += 1
        return jsonify(med), 201

    @app.route("/medications", methods=["GET"])
    def list_medications():
        return jsonify(list(state["medications"].values()))

    @app.route("/medications/<int:med_id>", methods=["GET"])
    def get_medication(med_id):
        med = state["medications"].get(med_id)
        if med is None:
            return error(f"medication {med_id} not found", 404)
        return jsonify(med)

    @app.route("/medications/<int:med_id>", methods=["PUT"])
    def update_medication(med_id):
        med = state["medications"].get(med_id)
        if med is None:
            return error(f"medication {med_id} not found", 404)
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return error("JSON body required", 400)
        payload, problem = _medication_payload(data, existing=med)
        if problem:
            return error(problem, 400)
        med.update(payload)
        return jsonify(med)

    @app.route("/medications/<int:med_id>", methods=["DELETE"])
    def delete_medication(med_id):
        if med_id not in state["medications"]:
            return error(f"medication {med_id} not found", 404)
        del state["medications"][med_id]
        for dose_id in [d for d, dose in state["doses"].items()
                        if dose["medication_id"] == med_id]:
            del state["doses"][dose_id]
        return jsonify({"deleted": med_id})

    @app.route("/medications/<int:med_id>/doses", methods=["POST"])
    def log_dose(med_id):
        med = state["medications"].get(med_id)
        if med is None:
            return error(f"medication {med_id} not found", 404)
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return error("JSON body required", 400)
        dose_date = data.get("date", date.today().isoformat())
        dose_time = data.get("time", datetime.now().strftime("%H:%M"))
        taken = data.get("taken", True)
        if _parse_date(dose_date) is None:
            return error("date must be a valid YYYY-MM-DD date", 400)
        if _parse_time(dose_time) is None:
            return error("time must be a valid HH:MM time", 400)
        if not isinstance(taken, bool):
            return error("taken must be a boolean", 400)
        dose = {"id": state["next_dose"], "medication_id": med_id,
                "date": dose_date, "time": dose_time, "taken": taken}
        state["doses"][dose["id"]] = dose
        state["next_dose"] += 1
        return jsonify(dose), 201

    @app.route("/medications/<int:med_id>/doses", methods=["GET"])
    def list_doses(med_id):
        if med_id not in state["medications"]:
            return error(f"medication {med_id} not found", 404)
        doses = [d for d in state["doses"].values()
                 if d["medication_id"] == med_id]
        day = request.args.get("date")
        if day:
            if _parse_date(day) is None:
                return error("date must be a valid YYYY-MM-DD date", 400)
            doses = [d for d in doses if d["date"] == day]
        doses.sort(key=lambda d: (d["date"], d["time"]))
        return jsonify(doses)

    @app.route("/medications/<int:med_id>/adherence", methods=["GET"])
    def adherence(med_id):
        med = state["medications"].get(med_id)
        if med is None:
            return error(f"medication {med_id} not found", 404)
        end = _parse_date(request.args.get("end")) or date.today()
        start = _parse_date(request.args.get("start")) or (end - timedelta(days=6))
        if request.args.get("start") and _parse_date(request.args.get("start")) is None:
            return error("start must be a valid YYYY-MM-DD date", 400)
        if request.args.get("end") and _parse_date(request.args.get("end")) is None:
            return error("end must be a valid YYYY-MM-DD date", 400)
        if start > end:
            return error("start must not be after end", 400)
        return jsonify(_adherence(med, start, end))

    @app.route("/missed", methods=["GET"])
    def missed_doses():
        try:
            days = int(request.args.get("days", 7))
        except ValueError:
            return error("days must be an integer", 400)
        if days < 1 or days > 90:
            return error("days must be between 1 and 90", 400)
        today = date.today()
        missed = []
        for offset in range(days):
            day = today - timedelta(days=offset)
            for med in state["medications"].values():
                taken = sum(
                    1 for dose in state["doses"].values()
                    if dose["medication_id"] == med["id"]
                    and dose["date"] == day.isoformat() and dose["taken"])
                outstanding = med["frequency_per_day"] - taken
                if outstanding > 0:
                    missed.append({
                        "medication_id": med["id"],
                        "medication_name": med["name"],
                        "date": day.isoformat(),
                        "missed_doses": outstanding,
                    })
        missed.sort(key=lambda m: (m["date"], m["medication_id"]))
        return jsonify(missed)

    @app.route("/stats", methods=["GET"])
    def stats():
        today = date.today()
        start = today - timedelta(days=6)
        expected = sum(m["frequency_per_day"] * 7
                       for m in state["medications"].values())
        taken = sum(
            1 for dose in state["doses"].values()
            if dose["taken"] and start.isoformat() <= dose["date"] <= today.isoformat())
        return jsonify({
            "total_medications": len(state["medications"]),
            "total_doses_logged": len(state["doses"]),
            "adherence_percent_7d": (
                round(100.0 * taken / expected, 1) if expected else 100.0),
        })

    return app
