"""Locksmith API (Flask, in-memory): service requests and technicians.

Requests are for a lockout, rekey or install, each with a base
charge (emergency call-outs cost half as much again). A technician
can hold one active job at a time; completing a job adds any parts
cost to the charge and frees the technician. Revenue totals
completed jobs.

Endpoints: POST/GET /technicians, POST/GET /requests
(?status=&service=), GET /requests/<id>,
POST /requests/<id>/assign, POST /requests/<id>/complete,
POST /requests/<id>/cancel, GET /revenue.
"""
from flask import Flask, jsonify, request

BASE_CHARGES = {"lockout": 45.00, "rekey": 60.00, "install": 90.00}
EMERGENCY_MULTIPLIER = 1.5
STATUSES = ("pending", "assigned", "completed", "cancelled")


def callout_charge(service, emergency=False):
    """Base charge for a service; raises ValueError if unknown."""
    if service not in BASE_CHARGES:
        raise ValueError(f"service must be one of {sorted(BASE_CHARGES)}")
    if not isinstance(emergency, bool):
        raise ValueError("emergency must be a boolean")
    charge = BASE_CHARGES[service]
    return round(charge * EMERGENCY_MULTIPLIER, 2) if emergency else charge


def create_app():
    app = Flask(__name__)
    app.config.update(TECHNICIANS={}, NEXT_TECH_ID=1,
                      REQUESTS={}, NEXT_REQUEST_ID=1)

    def err(msg, status):
        return jsonify({"error": msg}), status

    def body():
        data = request.get_json(silent=True)
        return data if isinstance(data, dict) else None

    def get_request(rid):
        item = app.config["REQUESTS"].get(rid)
        return (item, None) if item else (None, err(f"request {rid} not found", 404))

    def tech_busy(tech_id):
        return any(r["technician_id"] == tech_id and r["status"] == "assigned"
                   for r in app.config["REQUESTS"].values())

    @app.post("/technicians")
    def add_technician():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        if not isinstance(data.get("name"), str) or not data["name"].strip():
            return err("name is required and must be a non-empty string", 400)
        name = data["name"].strip()
        if any(t["name"].lower() == name.lower()
               for t in app.config["TECHNICIANS"].values()):
            return err(f"'{name}' is already a technician", 409)
        tid = app.config["NEXT_TECH_ID"]
        app.config["NEXT_TECH_ID"] += 1
        tech = {"id": tid, "name": name}
        app.config["TECHNICIANS"][tid] = tech
        return jsonify({**tech, "busy": False}), 201

    @app.get("/technicians")
    def list_technicians():
        return jsonify([{**t, "busy": tech_busy(t["id"])}
                        for t in sorted(app.config["TECHNICIANS"].values(),
                                        key=lambda t: t["id"])])

    @app.post("/requests")
    def create_request():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        for field in ("customer", "address"):
            if not isinstance(data.get(field), str) or not data[field].strip():
                return err(f"{field} is required and must be a "
                           "non-empty string", 400)
        try:
            charge = callout_charge(data.get("service"),
                                    data.get("emergency", False))
        except ValueError as exc:
            return err(str(exc), 400)
        rid = app.config["NEXT_REQUEST_ID"]
        app.config["NEXT_REQUEST_ID"] += 1
        job = {"id": rid, "customer": data["customer"].strip(),
               "address": data["address"].strip(),
               "service": data["service"],
               "emergency": data.get("emergency", False),
               "status": "pending", "technician_id": None,
               "charge": charge, "parts_cost": None, "total": None}
        app.config["REQUESTS"][rid] = job
        return jsonify(dict(job)), 201

    @app.get("/requests")
    def list_requests():
        items = sorted(app.config["REQUESTS"].values(), key=lambda r: r["id"])
        status = request.args.get("status")
        if status is not None:
            if status not in STATUSES:
                return err(f"status must be one of {list(STATUSES)}", 400)
            items = [r for r in items if r["status"] == status]
        service = request.args.get("service")
        if service is not None:
            if service not in BASE_CHARGES:
                return err(f"service must be one of {sorted(BASE_CHARGES)}", 400)
            items = [r for r in items if r["service"] == service]
        return jsonify([dict(r) for r in items])

    @app.get("/requests/<int:request_id>")
    def fetch_request(request_id):
        job, failure = get_request(request_id)
        return failure or jsonify(dict(job))

    @app.post("/requests/<int:request_id>/assign")
    def assign(request_id):
        job, failure = get_request(request_id)
        if failure:
            return failure
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        tech = app.config["TECHNICIANS"].get(data.get("technician_id"))
        if tech is None:
            return err(f"technician {data.get('technician_id')} not found", 404)
        if job["status"] != "pending":
            return err(f"only a pending request can be assigned "
                       f"(this one is {job['status']})", 409)
        if tech_busy(tech["id"]):
            return err(f"{tech['name']} is already on a job", 409)
        job["technician_id"] = tech["id"]
        job["status"] = "assigned"
        return jsonify(dict(job))

    @app.post("/requests/<int:request_id>/complete")
    def complete(request_id):
        job, failure = get_request(request_id)
        if failure:
            return failure
        data = body() or {}
        parts = data.get("parts_cost", 0)
        if (not isinstance(parts, (int, float)) or isinstance(parts, bool)
                or parts < 0):
            return err("parts_cost must be a non-negative number", 400)
        if job["status"] != "assigned":
            return err(f"only an assigned request can be completed "
                       f"(this one is {job['status']})", 409)
        job["parts_cost"] = round(float(parts), 2)
        job["total"] = round(job["charge"] + job["parts_cost"], 2)
        job["status"] = "completed"
        return jsonify(dict(job))

    @app.post("/requests/<int:request_id>/cancel")
    def cancel(request_id):
        job, failure = get_request(request_id)
        if failure:
            return failure
        if job["status"] not in ("pending", "assigned"):
            return err(f"a {job['status']} request cannot be cancelled", 409)
        job["status"] = "cancelled"
        return jsonify(dict(job))

    @app.get("/revenue")
    def revenue():
        jobs = list(app.config["REQUESTS"].values())
        done = [r for r in jobs if r["status"] == "completed"]
        return jsonify({
            "completed_jobs": len(done),
            "revenue": round(sum(r["total"] for r in done), 2),
            "open_jobs": sum(1 for r in jobs
                             if r["status"] in ("pending", "assigned")),
        })

    return app
