"""Electrician booking API.

In-memory store, fresh on every app start. Price = service base price
+ hourly rate for each hour beyond the first; emergency call-outs cost
50% extra. One crew means one active job per date+time slot. Revenue
counts completed jobs only.
"""
import re
from datetime import date
from flask import Flask, jsonify, request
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

BASE_PRICES = {"wiring": 8000, "panel_upgrade": 25000, "lighting": 5000,
               "repair": 4000, "inspection": 3000, "outlet_install": 2500}
HOURLY_RATE = 1500
EMERGENCY_MULTIPLIER = 1.5

def price_for(service, hours, emergency=False):
    price = BASE_PRICES[service] + (hours - 1) * HOURLY_RATE
    if emergency:
        price = round(price * EMERGENCY_MULTIPLIER, 2)
    return price

def create_app():
    app = Flask(__name__)
    jobs = {}
    counter = {"job": 0}

    def slot_taken(day, time):
        return any(j["date"] == day and j["time"] == time
                   and j["status"] == "booked" for j in jobs.values())

    @app.get("/prices")
    def prices():
        return jsonify({"base_prices": BASE_PRICES, "hourly_rate": HOURLY_RATE,
                        "emergency_multiplier": EMERGENCY_MULTIPLIER})

    @app.post("/jobs")
    def create_job():
        data = _body()
        if data is None:
            return _err("JSON body required")
        customer = data.get("customer")
        if not isinstance(customer, str) or not customer.strip():
            return _err("customer must be a non-empty string")
        service = data.get("service")
        if service not in BASE_PRICES:
            return _err(f"service must be one of {sorted(BASE_PRICES)}")
        if not _valid_date(data.get("date")):
            return _err("date must be a valid YYYY-MM-DD date")
        if not isinstance(data.get("time"), str) or not _TIME.match(data["time"]):
            return _err("time must be HH:MM (24-hour)")
        hours = data.get("hours", 1)
        if not _is_int(hours) or not 1 <= hours <= 12:
            return _err("hours must be an integer between 1 and 12")
        emergency = data.get("emergency", False)
        if not isinstance(emergency, bool):
            return _err("emergency must be a boolean")
        if slot_taken(data["date"], data["time"]):
            return _err("that date and time slot is already booked", 409)
        counter["job"] += 1
        job = {"id": counter["job"], "customer": customer.strip(),
               "service": service, "date": data["date"], "time": data["time"],
               "hours": hours, "emergency": emergency,
               "price": price_for(service, hours, emergency), "status": "booked"}
        jobs[job["id"]] = job
        return jsonify(job), 201

    @app.get("/jobs")
    def list_jobs():
        status = request.args.get("status")
        if status is not None and status not in ("booked", "completed", "cancelled"):
            return _err("status must be booked, completed or cancelled")
        items = [j for j in jobs.values() if status is None or j["status"] == status]
        return jsonify({"jobs": sorted(items, key=lambda j: j["id"])})

    @app.get("/jobs/<int:job_id>")
    def get_job(job_id):
        job = jobs.get(job_id)
        if job is None:
            return _err("job not found", 404)
        return jsonify(job)

    def _transition(job_id, target):
        job = jobs.get(job_id)
        if job is None:
            return _err("job not found", 404)
        if job["status"] != "booked":
            return _err(f"cannot mark a {job['status']} job as {target}", 409)
        job["status"] = target
        return jsonify(job)

    @app.post("/jobs/<int:job_id>/complete")
    def complete_job(job_id):
        return _transition(job_id, "completed")

    @app.post("/jobs/<int:job_id>/cancel")
    def cancel_job(job_id):
        return _transition(job_id, "cancelled")

    @app.get("/revenue")
    def revenue():
        done = [j for j in jobs.values() if j["status"] == "completed"]
        return jsonify({"total_revenue": sum(j["price"] for j in done),
                        "completed_jobs": len(done)})

    @app.get("/summary")
    def summary():
        by_service = {}
        for j in jobs.values():
            if j["status"] == "completed":
                by_service[j["service"]] = by_service.get(j["service"], 0) + j["price"]
        return jsonify({
            "total_jobs": len(jobs),
            "booked": sum(1 for j in jobs.values() if j["status"] == "booked"),
            "completed": sum(1 for j in jobs.values() if j["status"] == "completed"),
            "cancelled": sum(1 for j in jobs.values() if j["status"] == "cancelled"),
            "total_revenue": sum(by_service.values()),
            "revenue_by_service": by_service})

    return app

if __name__ == "__main__":
    create_app().run(debug=True)
