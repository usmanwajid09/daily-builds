"""Cobbler API: shoe-repair jobs, quotes and revenue.

In-memory store, fresh on every app start. Each repair type has a base
price; a job's quote is base * pairs, plus 50% for a rush job. Extra work
found on the bench can be added to the quote, jobs move through
received -> in_progress -> ready -> collected, and revenue counts
collected jobs only.
"""
from flask import Flask, jsonify, request

PRICES = {"resole": 2500, "heel_replacement": 1200, "stitching": 800,
          "polish": 500, "zip_replacement": 1500, "stretching": 700}
STATUSES = ["received", "in_progress", "ready", "collected"]
RUSH_MULTIPLIER = 1.5


def _err(message, status=400):
    return jsonify({"error": message}), status


def _body():
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else None


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def create_app():
    app = Flask(__name__)
    jobs = {}
    counter = {"job": 0}

    @app.get("/prices")
    def prices():
        return jsonify(PRICES)

    @app.post("/jobs")
    def create_job():
        data = _body()
        if data is None:
            return _err("JSON object body required")
        customer = data.get("customer_name")
        description, repair = data.get("shoe_description"), data.get("repair_type")
        pairs, rush = data.get("pairs", 1), data.get("rush", False)
        if not isinstance(customer, str) or not customer.strip():
            return _err("customer_name must be a non-empty string")
        if not isinstance(description, str) or not description.strip():
            return _err("shoe_description must be a non-empty string")
        if repair not in PRICES:
            return _err(f"repair_type must be one of {sorted(PRICES)}")
        if not _is_int(pairs) or pairs <= 0:
            return _err("pairs must be an integer > 0")
        if not isinstance(rush, bool):
            return _err("rush must be a boolean")
        quote = PRICES[repair] * pairs
        if rush:
            quote = round(quote * RUSH_MULTIPLIER, 2)
        counter["job"] += 1
        job = {"id": counter["job"], "customer_name": customer.strip(),
               "shoe_description": description.strip(), "repair_type": repair,
               "pairs": pairs, "rush": rush, "quote": quote,
               "extra_charges": [], "status": "received"}
        jobs[job["id"]] = job
        return jsonify(job), 201

    @app.get("/jobs")
    def list_jobs():
        status = request.args.get("status")
        if status is not None and status not in STATUSES + ["cancelled"]:
            return _err(f"status must be one of {STATUSES + ['cancelled']}")
        return jsonify([j for j in jobs.values()
                        if status is None or j["status"] == status])

    @app.get("/jobs/<int:job_id>")
    def get_job(job_id):
        job = jobs.get(job_id)
        return jsonify(job) if job else _err("job not found", 404)

    @app.post("/jobs/<int:job_id>/extra-charge")
    def extra_charge(job_id):
        job = jobs.get(job_id)
        if not job:
            return _err("job not found", 404)
        data = _body() or {}
        amount, reason = data.get("amount"), data.get("reason")
        if not _is_number(amount) or amount <= 0:
            return _err("amount must be a number > 0")
        if not isinstance(reason, str) or not reason.strip():
            return _err("reason must be a non-empty string")
        if job["status"] in ("collected", "cancelled"):
            return _err(f"cannot add charges to a {job['status']} job", 409)
        job["extra_charges"].append({"amount": amount, "reason": reason.strip()})
        job["quote"] = round(job["quote"] + amount, 2)
        return jsonify(job)

    @app.post("/jobs/<int:job_id>/advance")
    def advance(job_id):
        job = jobs.get(job_id)
        if not job:
            return _err("job not found", 404)
        if job["status"] not in STATUSES[:-1]:
            return _err(f"cannot advance a {job['status']} job", 409)
        job["status"] = STATUSES[STATUSES.index(job["status"]) + 1]
        return jsonify(job)

    @app.post("/jobs/<int:job_id>/cancel")
    def cancel(job_id):
        job = jobs.get(job_id)
        if not job:
            return _err("job not found", 404)
        if job["status"] != "received":
            return _err(f"cannot cancel a {job['status']} job", 409)
        job["status"] = "cancelled"
        return jsonify(job)

    @app.get("/revenue")
    def revenue():
        collected = [j for j in jobs.values() if j["status"] == "collected"]
        return jsonify({"collected_jobs": len(collected),
                        "total_revenue": round(sum(j["quote"] for j in collected), 2)})

    return app
