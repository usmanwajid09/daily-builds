"""Locksmith dispatch API.

Jobs are priced from a fixed service menu; emergency call-outs carry a
50% surcharge. Each technician has a daily job cap, enforced at dispatch
time. Revenue is only counted once a job is completed.
"""
from datetime import date

from flask import Flask, jsonify, request

SERVICES = {
    "lockout": 75.0,
    "rekey": 60.0,
    "lock_install": 120.0,
    "safe_opening": 180.0,
    "key_duplication": 15.0,
}
EMERGENCY_SURCHARGE_RATE = 0.50
DEFAULT_DAILY_CAP = 6


def _err(message, status=400):
    return jsonify({"error": message}), status


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def create_app():
    app = Flask(__name__)
    store = {"technicians": {}, "jobs": {}, "next_tech": 1, "next_job": 1}

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    @app.get("/services")
    def services():
        return jsonify({"services": SERVICES,
                        "emergency_surcharge_rate": EMERGENCY_SURCHARGE_RATE})

    @app.post("/technicians")
    def add_technician():
        data = request.get_json(silent=True) or {}
        name = data.get("name")
        cap = data.get("daily_cap", DEFAULT_DAILY_CAP)
        if not isinstance(name, str) or not name.strip():
            return _err("name is required")
        if not isinstance(cap, int) or isinstance(cap, bool) or cap < 1:
            return _err("daily_cap must be a positive integer")
        tech = {"id": store["next_tech"], "name": name.strip(), "daily_cap": cap}
        store["technicians"][tech["id"]] = tech
        store["next_tech"] += 1
        return jsonify(tech), 201

    @app.get("/technicians")
    def list_technicians():
        return jsonify({"technicians": list(store["technicians"].values())})

    @app.post("/jobs")
    def create_job():
        data = request.get_json(silent=True) or {}
        customer = data.get("customer")
        service = data.get("service")
        address = data.get("address")
        emergency = data.get("emergency", False)
        job_date = data.get("date", date.today().isoformat())
        if not isinstance(customer, str) or not customer.strip():
            return _err("customer is required")
        if service not in SERVICES:
            return _err(f"service must be one of {sorted(SERVICES)}")
        if not isinstance(address, str) or not address.strip():
            return _err("address is required")
        if not isinstance(emergency, bool):
            return _err("emergency must be a boolean")
        try:
            date.fromisoformat(job_date)
        except (TypeError, ValueError):
            return _err("date must be YYYY-MM-DD")
        base = SERVICES[service]
        surcharge = round(base * EMERGENCY_SURCHARGE_RATE, 2) if emergency else 0.0
        job = {
            "id": store["next_job"], "customer": customer.strip(),
            "service": service, "address": address.strip(), "date": job_date,
            "emergency": emergency, "base_price": base,
            "emergency_surcharge": surcharge, "price": round(base + surcharge, 2),
            "status": "pending", "technician_id": None,
        }
        store["jobs"][job["id"]] = job
        store["next_job"] += 1
        return jsonify(job), 201

    @app.get("/jobs")
    def list_jobs():
        jobs = list(store["jobs"].values())
        status = request.args.get("status")
        if status:
            jobs = [j for j in jobs if j["status"] == status]
        return jsonify({"jobs": jobs})

    @app.get("/jobs/<int:job_id>")
    def get_job(job_id):
        job = store["jobs"].get(job_id)
        if job is None:
            return _err("job not found", 404)
        return jsonify(job)

    @app.post("/jobs/<int:job_id>/dispatch")
    def dispatch(job_id):
        job = store["jobs"].get(job_id)
        if job is None:
            return _err("job not found", 404)
        data = request.get_json(silent=True) or {}
        tech = store["technicians"].get(data.get("technician_id"))
        if tech is None:
            return _err("technician not found", 404)
        if job["status"] != "pending":
            return _err(f"job is {job['status']}, cannot dispatch", 409)
        assigned = sum(1 for j in store["jobs"].values()
                       if j["technician_id"] == tech["id"]
                       and j["date"] == job["date"]
                       and j["status"] in ("dispatched", "completed"))
        if assigned >= tech["daily_cap"]:
            return _err("technician has reached daily cap", 409)
        job["technician_id"] = tech["id"]
        job["status"] = "dispatched"
        return jsonify(job)

    @app.post("/jobs/<int:job_id>/complete")
    def complete(job_id):
        job = store["jobs"].get(job_id)
        if job is None:
            return _err("job not found", 404)
        if job["status"] != "dispatched":
            return _err(f"job is {job['status']}, cannot complete", 409)
        job["status"] = "completed"
        return jsonify(job)

    @app.post("/jobs/<int:job_id>/cancel")
    def cancel(job_id):
        job = store["jobs"].get(job_id)
        if job is None:
            return _err("job not found", 404)
        if job["status"] == "completed":
            return _err("completed job cannot be cancelled", 409)
        job["status"] = "cancelled"
        return jsonify(job)

    @app.get("/summary")
    def summary():
        jobs = list(store["jobs"].values())
        completed = [j for j in jobs if j["status"] == "completed"]
        by_service = {}
        for j in completed:
            by_service[j["service"]] = round(
                by_service.get(j["service"], 0.0) + j["price"], 2)
        return jsonify({
            "total_jobs": len(jobs),
            "pending": sum(1 for j in jobs if j["status"] == "pending"),
            "dispatched": sum(1 for j in jobs if j["status"] == "dispatched"),
            "completed": len(completed),
            "cancelled": sum(1 for j in jobs if j["status"] == "cancelled"),
            "revenue": round(sum(j["price"] for j in completed), 2),
            "revenue_by_service": by_service,
            "technicians": len(store["technicians"]),
        })

    return app


if __name__ == "__main__":
    create_app().run(debug=True)
