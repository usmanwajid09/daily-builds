"""Print Shop API (Flask, in-memory): print jobs with price quotes.

A job is priced from pages x copies at a per-page rate (black &
white or colour), scaled by paper size, plus an optional binding
fee. Jobs move queued -> printing -> ready -> collected, one step
at a time; only a queued job can be cancelled. Revenue counts
collected jobs, with the value still in the pipeline reported too.

Endpoints: POST /quote, POST/GET /jobs (?status=), GET /jobs/<id>,
POST /jobs/<id>/advance, POST /jobs/<id>/cancel, GET /revenue.
"""
from flask import Flask, jsonify, request

PAGE_RATES = {"bw": 0.10, "colour": 0.50}
PAPER_MULTIPLIERS = {"A4": 1.0, "A3": 2.0, "A5": 0.6}
BINDING_FEES = {"none": 0.0, "staple": 0.50, "spiral": 3.00}
STATUSES = ("queued", "printing", "ready", "collected", "cancelled")
NEXT_STATUS = {"queued": "printing", "printing": "ready", "ready": "collected"}


def quote_price(pages, copies, colour=False, paper_size="A4", binding="none"):
    """Price a print job; raises ValueError on invalid inputs."""
    for name, value in (("pages", pages), ("copies", copies)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not isinstance(colour, bool):
        raise ValueError("colour must be a boolean")
    if paper_size not in PAPER_MULTIPLIERS:
        raise ValueError(f"paper_size must be one of {sorted(PAPER_MULTIPLIERS)}")
    if binding not in BINDING_FEES:
        raise ValueError(f"binding must be one of {sorted(BINDING_FEES)}")
    rate = PAGE_RATES["colour" if colour else "bw"]
    printing = pages * copies * rate * PAPER_MULTIPLIERS[paper_size]
    return round(printing + BINDING_FEES[binding] * copies, 2)


def create_app():
    app = Flask(__name__)
    app.config.update(JOBS={}, NEXT_JOB_ID=1)

    def err(msg, status):
        return jsonify({"error": msg}), status

    def body():
        data = request.get_json(silent=True)
        return data if isinstance(data, dict) else None

    def get_job(jid):
        item = app.config["JOBS"].get(jid)
        return (item, None) if item else (None, err(f"job {jid} not found", 404))

    def parse_spec(data):
        """Validate job fields; return (spec, price) or (None, error)."""
        if not isinstance(data.get("customer"), str) or not data["customer"].strip():
            return None, err("customer is required and must be a non-empty string", 400)
        spec = {"customer": data["customer"].strip(),
                "pages": data.get("pages"), "copies": data.get("copies", 1),
                "colour": data.get("colour", False),
                "paper_size": data.get("paper_size", "A4"),
                "binding": data.get("binding", "none")}
        try:
            price = quote_price(spec["pages"], spec["copies"], spec["colour"],
                                spec["paper_size"], spec["binding"])
        except ValueError as exc:
            return None, err(str(exc), 400)
        return (spec, price), None

    @app.post("/quote")
    def quote():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        parsed, failure = parse_spec({**data, "customer": "quote"})
        if failure:
            return failure
        spec, price = parsed
        return jsonify({**{k: spec[k] for k in spec if k != "customer"},
                        "price": price})

    @app.post("/jobs")
    def submit_job():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        parsed, failure = parse_spec(data)
        if failure:
            return failure
        spec, price = parsed
        jid = app.config["NEXT_JOB_ID"]
        app.config["NEXT_JOB_ID"] += 1
        job = {"id": jid, **spec, "price": price, "status": "queued"}
        app.config["JOBS"][jid] = job
        return jsonify(dict(job)), 201

    @app.get("/jobs")
    def list_jobs():
        items = sorted(app.config["JOBS"].values(), key=lambda j: j["id"])
        status = request.args.get("status")
        if status is not None:
            if status not in STATUSES:
                return err(f"status must be one of {list(STATUSES)}", 400)
            items = [j for j in items if j["status"] == status]
        return jsonify([dict(j) for j in items])

    @app.get("/jobs/<int:job_id>")
    def fetch_job(job_id):
        job, failure = get_job(job_id)
        return failure or jsonify(dict(job))

    @app.post("/jobs/<int:job_id>/advance")
    def advance_job(job_id):
        job, failure = get_job(job_id)
        if failure:
            return failure
        if job["status"] not in NEXT_STATUS:
            return err(f"a {job['status']} job cannot be advanced", 409)
        job["status"] = NEXT_STATUS[job["status"]]
        return jsonify(dict(job))

    @app.post("/jobs/<int:job_id>/cancel")
    def cancel_job(job_id):
        job, failure = get_job(job_id)
        if failure:
            return failure
        if job["status"] != "queued":
            return err(f"only a queued job can be cancelled "
                       f"(this one is {job['status']})", 409)
        job["status"] = "cancelled"
        return jsonify(dict(job))

    @app.get("/revenue")
    def revenue():
        jobs = list(app.config["JOBS"].values())
        collected = [j for j in jobs if j["status"] == "collected"]
        pipeline = [j for j in jobs if j["status"] in NEXT_STATUS]
        return jsonify({
            "collected_jobs": len(collected),
            "revenue": round(sum(j["price"] for j in collected), 2),
            "pipeline_jobs": len(pipeline),
            "pipeline_value": round(sum(j["price"] for j in pipeline), 2),
        })

    return app
