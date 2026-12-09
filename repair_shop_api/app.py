"""Repair shop API (Flask, in-memory): repair tickets and status flow.

Status flow: received -> diagnosing -> repairing -> ready -> collected.
Endpoints: POST/GET /tickets (?status=), GET /tickets/<id>,
POST /tickets/<id>/status {status} (next step only),
POST /tickets/<id>/estimate {estimated_cost}, GET /stats.
"""
from flask import Flask, jsonify, request

STATUS_FLOW = ["received", "diagnosing", "repairing", "ready", "collected"]


def next_status(status):
    """Return the next status in the flow, or None at the end / if unknown."""
    if status not in STATUS_FLOW:
        return None
    index = STATUS_FLOW.index(status)
    return STATUS_FLOW[index + 1] if index + 1 < len(STATUS_FLOW) else None


def create_app():
    app = Flask(__name__)
    app.config.update(TICKETS={}, NEXT_TICKET_ID=1)

    def err(msg, status):
        return jsonify({"error": msg}), status

    def body():
        data = request.get_json(silent=True)
        return data if isinstance(data, dict) else None

    def get_ticket(ticket_id):
        ticket = app.config["TICKETS"].get(ticket_id)
        return (ticket, None) if ticket else (None, err(f"ticket {ticket_id} not found", 404))

    def valid_cost(value):
        return (isinstance(value, (int, float)) and not isinstance(value, bool)
                and 0 <= value <= 100000)

    @app.post("/tickets")
    def create_ticket():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        for field in ("customer_name", "device", "issue"):
            if not isinstance(data.get(field), str) or not data[field].strip():
                return err(f"{field} is required and must be a non-empty string", 400)
        estimate = data.get("estimated_cost", 0)
        if not valid_cost(estimate):
            return err("estimated_cost must be a number between 0 and 100000", 400)
        contact = data.get("contact", "")
        if not isinstance(contact, str):
            return err("contact must be a string", 400)
        ticket_id = app.config["NEXT_TICKET_ID"]
        app.config["NEXT_TICKET_ID"] += 1
        ticket = {"id": ticket_id, "customer_name": data["customer_name"].strip(),
                  "device": data["device"].strip(), "issue": data["issue"].strip(),
                  "contact": contact.strip(), "estimated_cost": round(float(estimate), 2),
                  "status": "received"}
        app.config["TICKETS"][ticket_id] = ticket
        return jsonify(dict(ticket)), 201

    @app.get("/tickets")
    def list_tickets():
        items = sorted(app.config["TICKETS"].values(), key=lambda t: t["id"])
        status = request.args.get("status")
        if status is not None:
            if status not in STATUS_FLOW:
                return err(f"status must be one of {STATUS_FLOW}", 400)
            items = [t for t in items if t["status"] == status]
        return jsonify([dict(t) for t in items])

    @app.get("/tickets/<int:ticket_id>")
    def fetch_ticket(ticket_id):
        ticket, failure = get_ticket(ticket_id)
        return failure or jsonify(dict(ticket))

    @app.post("/tickets/<int:ticket_id>/status")
    def update_status(ticket_id):
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        new_status = data.get("status")
        if new_status not in STATUS_FLOW:
            return err(f"status must be one of {STATUS_FLOW}", 400)
        ticket, failure = get_ticket(ticket_id)
        if failure:
            return failure
        expected = next_status(ticket["status"])
        if expected is None:
            return err(f"ticket is already {ticket['status']} and cannot move further", 409)
        if new_status != expected:
            return err(f"ticket must move from {ticket['status']} to {expected}, "
                       f"not {new_status}", 409)
        ticket["status"] = new_status
        return jsonify(dict(ticket))

    @app.post("/tickets/<int:ticket_id>/advance")
    def advance_ticket(ticket_id):
        ticket, failure = get_ticket(ticket_id)
        if failure:
            return failure
        expected = next_status(ticket["status"])
        if expected is None:
            return err("ticket is already collected and cannot move further", 409)
        ticket["status"] = expected
        return jsonify(dict(ticket))

    @app.post("/tickets/<int:ticket_id>/estimate")
    def update_estimate(ticket_id):
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        if "estimated_cost" not in data or not valid_cost(data["estimated_cost"]):
            return err("estimated_cost must be a number between 0 and 100000", 400)
        ticket, failure = get_ticket(ticket_id)
        if failure:
            return failure
        if ticket["status"] == "collected":
            return err("cannot change the estimate of a collected ticket", 409)
        ticket["estimated_cost"] = round(float(data["estimated_cost"]), 2)
        return jsonify(dict(ticket))

    @app.get("/stats")
    def stats():
        counts = {status: 0 for status in STATUS_FLOW}
        total = 0.0
        for ticket in app.config["TICKETS"].values():
            counts[ticket["status"]] += 1
            total += ticket["estimated_cost"]
        return jsonify({"total_tickets": len(app.config["TICKETS"]),
                        "by_status": counts,
                        "total_estimated_cost": round(total, 2)})

    return app
