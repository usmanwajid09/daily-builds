"""Plumber dispatch API: call-outs assigned to a small plumber roster.

In-memory store, fresh on every app start. Each issue type has a call-out
fee plus an hourly rate; priority multiplies the whole quote (urgent
x1.5, emergency x2). A plumber can hold only one job per date+time slot.
Jobs move dispatched -> completed (or cancelled); revenue counts
completed jobs only, broken down per plumber.
"""
import re
from datetime import date

from flask import Flask, jsonify, request

# call-out fee, hourly rate
ISSUES = {"leak": (2000, 2500), "blockage": (2500, 2500),
          "boiler_repair": (4000, 4000), "bathroom_install": (5000, 3500),
          "tap_replacement": (1500, 2000)}
PRIORITY_MULTIPLIER = {"normal": 1.0, "urgent": 1.5, "emergency": 2.0}
PLUMBERS = ["Imran", "Shahid", "Naveed"]
MAX_ESTIMATED_HOURS = 12
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIME = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


def _err(message, status=400):
    return jsonify({"error": message}), status


def _body():
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else None


def _valid_date(v):
    if not isinstance(v, str) or not _DATE.match(v):
        return False
    try:
        date.fromisoformat(v)
    except ValueError:
        return False
    return True


def price_for(issue, estimated_hours, priority):
    callout, hourly = ISSUES[issue]
    return round((callout + hourly * estimated_hours)
                 * PRIORITY_MULTIPLIER[priority], 2)


def create_app():
    app = Flask(__name__)
    jobs, counter = {}, {"id": 0}

    @app.get("/rates")
    def rates():
        return jsonify({
            "issues": {k: {"callout_fee": v[0], "hourly_rate": v[1]}
                       for k, v in ISSUES.items()},
            "priority_multiplier": PRIORITY_MULTIPLIER, "plumbers": PLUMBERS})

    @app.post("/jobs")
    def create_job():
        data = _body()
        if data is None:
            return _err("JSON object body required")
        name, address = data.get("customer_name"), data.get("address")
        issue, plumber = data.get("issue"), data.get("plumber")
        day, time = data.get("date"), data.get("time")
        hours = data.get("estimated_hours", 1)
        priority = data.get("priority", "normal")
        if not isinstance(name, str) or not name.strip():
            return _err("customer_name must be a non-empty string")
        if not isinstance(address, str) or not address.strip():
            return _err("address must be a non-empty string")
        if issue not in ISSUES:
            return _err(f"issue must be one of {sorted(ISSUES)}")
        if plumber not in PLUMBERS:
            return _err(f"plumber must be one of {PLUMBERS}")
        if not _valid_date(day):
            return _err("date must be a valid YYYY-MM-DD date")
        if not isinstance(time, str) or not _TIME.match(time):
            return _err("time must be HH:MM (24h)")
        if isinstance(hours, bool) or not isinstance(hours, (int, float)) \
                or not 0 < hours <= MAX_ESTIMATED_HOURS:
            return _err(f"estimated_hours must be a number 0-{MAX_ESTIMATED_HOURS}")
        if priority not in PRIORITY_MULTIPLIER:
            return _err(f"priority must be one of {sorted(PRIORITY_MULTIPLIER)}")
        clash = any(j["plumber"] == plumber and j["date"] == day
                    and j["time"] == time and j["status"] != "cancelled"
                    for j in jobs.values())
        if clash:
            return _err(f"{plumber} already has a job on {day} at {time}", 409)
        counter["id"] += 1
        job = {"id": counter["id"], "customer_name": name.strip(),
               "address": address.strip(), "issue": issue, "plumber": plumber,
               "date": day, "time": time, "estimated_hours": hours,
               "priority": priority,
               "price": price_for(issue, hours, priority),
               "status": "dispatched"}
        jobs[job["id"]] = job
        return jsonify(job), 201

    @app.get("/jobs")
    def list_jobs():
        items = list(jobs.values())
        for key in ("status", "issue", "plumber", "priority", "date"):
            if request.args.get(key):
                items = [j for j in items if str(j[key]) == request.args[key]]
        return jsonify(items)

    @app.get("/jobs/<int:job_id>")
    def get_job(job_id):
        job = jobs.get(job_id)
        return jsonify(job) if job else _err("job not found", 404)

    def _transition(job_id, action):
        job = jobs.get(job_id)
        if not job:
            return _err("job not found", 404)
        if job["status"] != "dispatched":
            return _err(f"cannot {action} a {job['status']} job", 409)
        job["status"] = "completed" if action == "complete" else "cancelled"
        return jsonify(job)

    @app.post("/jobs/<int:job_id>/complete")
    def complete_job(job_id):
        return _transition(job_id, "complete")

    @app.post("/jobs/<int:job_id>/cancel")
    def cancel_job(job_id):
        return _transition(job_id, "cancel")

    @app.get("/revenue")
    def revenue():
        done = [j for j in jobs.values() if j["status"] == "completed"]
        by_plumber = {p: sum(j["price"] for j in done if j["plumber"] == p)
                      for p in PLUMBERS}
        return jsonify({"completed_jobs": len(done),
                        "total_revenue": sum(j["price"] for j in done),
                        "emergency_jobs": sum(1 for j in done
                                              if j["priority"] == "emergency"),
                        "revenue_by_plumber": by_plumber})

    return app
