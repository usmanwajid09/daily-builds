"""Bike repair API: workshop jobs with a daily mechanic capacity.

In-memory store, fresh on every app start. Each service has a fixed
labour price; urgent jobs pay 50% extra labour, and an optional parts
cost is added as-is. The workshop takes a limited number of jobs per
day. Jobs move booked -> in_progress -> completed (or cancelled before
completion); revenue counts completed jobs only.
"""
import re
from datetime import date

from flask import Flask, jsonify, request

SERVICES = {"tune_up": 2500, "brake_service": 1800, "gear_adjust": 1500,
            "wheel_true": 2000, "puncture": 800, "full_overhaul": 9000}
BIKE_TYPES = {"road", "mountain", "hybrid", "electric", "kids"}
URGENT_SURCHARGE = 0.50
JOBS_PER_DAY = 4
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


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


def price_for(service, urgent, parts_cost):
    labour = SERVICES[service]
    if urgent:
        labour = round(labour * (1 + URGENT_SURCHARGE), 2)
    return labour + parts_cost


def create_app():
    app = Flask(__name__)
    jobs, counter = {}, {"id": 0}

    @app.get("/services")
    def services():
        return jsonify({"services": SERVICES, "bike_types": sorted(BIKE_TYPES),
                        "urgent_surcharge": URGENT_SURCHARGE,
                        "jobs_per_day": JOBS_PER_DAY})

    @app.post("/jobs")
    def create_job():
        data = _body()
        if data is None:
            return _err("JSON object body required")
        name, service = data.get("customer_name"), data.get("service")
        bike, day = data.get("bike_type"), data.get("date")
        urgent, parts = data.get("urgent", False), data.get("parts_cost", 0)
        if not isinstance(name, str) or not name.strip():
            return _err("customer_name must be a non-empty string")
        if service not in SERVICES:
            return _err(f"service must be one of {sorted(SERVICES)}")
        if bike not in BIKE_TYPES:
            return _err(f"bike_type must be one of {sorted(BIKE_TYPES)}")
        if not _valid_date(day):
            return _err("date must be a valid YYYY-MM-DD date")
        if not isinstance(urgent, bool):
            return _err("urgent must be true or false")
        if isinstance(parts, bool) or not isinstance(parts, (int, float)) or parts < 0:
            return _err("parts_cost must be a non-negative number")
        todays = [j for j in jobs.values()
                  if j["date"] == day and j["status"] != "cancelled"]
        if len(todays) >= JOBS_PER_DAY:
            return _err(f"workshop is fully booked on {day} "
                        f"({JOBS_PER_DAY} jobs/day)", 409)
        counter["id"] += 1
        job = {"id": counter["id"], "customer_name": name.strip(),
               "service": service, "bike_type": bike, "date": day,
               "urgent": urgent, "parts_cost": parts,
               "price": price_for(service, urgent, parts), "status": "booked"}
        jobs[job["id"]] = job
        return jsonify(job), 201

    @app.get("/jobs")
    def list_jobs():
        items = list(jobs.values())
        for key in ("status", "service", "bike_type", "date"):
            if request.args.get(key):
                items = [j for j in items if str(j[key]) == request.args[key]]
        if request.args.get("urgent") in ("true", "false"):
            want = request.args["urgent"] == "true"
            items = [j for j in items if j["urgent"] is want]
        return jsonify(items)

    @app.get("/jobs/<int:job_id>")
    def get_job(job_id):
        job = jobs.get(job_id)
        return jsonify(job) if job else _err("job not found", 404)

    def _move(job_id, allowed, target, verb):
        job = jobs.get(job_id)
        if not job:
            return _err("job not found", 404)
        if job["status"] not in allowed:
            return _err(f"cannot {verb} a {job['status']} job", 409)
        job["status"] = target
        return jsonify(job)

    @app.post("/jobs/<int:job_id>/start")
    def start_job(job_id):
        return _move(job_id, {"booked"}, "in_progress", "start")

    @app.post("/jobs/<int:job_id>/complete")
    def complete_job(job_id):
        return _move(job_id, {"in_progress"}, "completed", "complete")

    @app.post("/jobs/<int:job_id>/cancel")
    def cancel_job(job_id):
        return _move(job_id, {"booked", "in_progress"}, "cancelled", "cancel")

    @app.get("/revenue")
    def revenue():
        done = [j for j in jobs.values() if j["status"] == "completed"]
        by_service = {s: sum(j["price"] for j in done if j["service"] == s)
                      for s in SERVICES}
        return jsonify({"completed_jobs": len(done),
                        "total_revenue": sum(j["price"] for j in done),
                        "urgent_jobs": sum(1 for j in done if j["urgent"]),
                        "revenue_by_service": by_service})

    return app
