"""Museum API (Flask, in-memory): exhibitions and tickets.

Endpoints: POST/GET /exhibitions, GET /exhibitions/<id>,
POST /exhibitions/<id>/tickets, GET /tickets
(?exhibition_id=&status=), GET /tickets/<id>,
POST /tickets/<id>/cancel, GET /summary. Buying more tickets than
the remaining capacity is rejected with 409; cancelling a ticket
order refunds it and restores the capacity.
"""
from flask import Flask, jsonify, request


def remaining_capacity(capacity, tickets_sold):
    """Tickets still available for an exhibition."""
    return capacity - tickets_sold


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def create_app():
    app = Flask(__name__)
    app.config.update(EXHIBITIONS={}, TICKETS={},
                      NEXT_EXHIBITION_ID=1, NEXT_TICKET_ID=1)

    def err(msg, status):
        return jsonify({"error": msg}), status

    def body():
        data = request.get_json(silent=True)
        return data if isinstance(data, dict) else None

    def get_exhibition(eid):
        item = app.config["EXHIBITIONS"].get(eid)
        return (item, None) if item else (None, err(f"exhibition {eid} not found", 404))

    def get_ticket(tid):
        item = app.config["TICKETS"].get(tid)
        return (item, None) if item else (None, err(f"ticket {tid} not found", 404))

    def sold(exhibition_id):
        return sum(t["quantity"] for t in app.config["TICKETS"].values()
                   if t["exhibition_id"] == exhibition_id
                   and t["status"] == "confirmed")

    def view(exhibition):
        tickets_sold = sold(exhibition["id"])
        return {**exhibition, "tickets_sold": tickets_sold,
                "remaining": remaining_capacity(exhibition["capacity"],
                                                tickets_sold)}

    @app.post("/exhibitions")
    def create_exhibition():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        title = data.get("title")
        if not isinstance(title, str) or not title.strip():
            return err("title is required and must be a non-empty string", 400)
        capacity = data.get("capacity")
        if not _is_int(capacity) or capacity <= 0:
            return err("capacity is required and must be a positive integer", 400)
        price = data.get("ticket_price")
        if not _is_number(price) or price < 0:
            return err("ticket_price is required and must be a "
                       "non-negative number", 400)
        title = title.strip()
        if any(e["title"].lower() == title.lower()
               for e in app.config["EXHIBITIONS"].values()):
            return err(f"exhibition '{title}' already exists", 409)
        eid = app.config["NEXT_EXHIBITION_ID"]
        app.config["NEXT_EXHIBITION_ID"] += 1
        exhibition = {"id": eid, "title": title, "capacity": capacity,
                      "ticket_price": round(float(price), 2)}
        app.config["EXHIBITIONS"][eid] = exhibition
        return jsonify(view(exhibition)), 201

    @app.get("/exhibitions")
    def list_exhibitions():
        return jsonify([view(e) for e in sorted(
            app.config["EXHIBITIONS"].values(), key=lambda e: e["id"])])

    @app.get("/exhibitions/<int:exhibition_id>")
    def fetch_exhibition(exhibition_id):
        exhibition, failure = get_exhibition(exhibition_id)
        return failure or jsonify(view(exhibition))

    @app.post("/exhibitions/<int:exhibition_id>/tickets")
    def buy_tickets(exhibition_id):
        exhibition, failure = get_exhibition(exhibition_id)
        if failure:
            return failure
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        buyer = data.get("buyer_name")
        if not isinstance(buyer, str) or not buyer.strip():
            return err("buyer_name is required and must be a "
                       "non-empty string", 400)
        quantity = data.get("quantity", 1)
        if not _is_int(quantity) or quantity <= 0:
            return err("quantity must be a positive integer", 400)
        remaining = remaining_capacity(exhibition["capacity"], sold(exhibition_id))
        if quantity > remaining:
            return err(f"only {remaining} ticket(s) remaining for "
                       f"'{exhibition['title']}'", 409)
        tid = app.config["NEXT_TICKET_ID"]
        app.config["NEXT_TICKET_ID"] += 1
        ticket = {"id": tid, "exhibition_id": exhibition_id,
                  "buyer_name": buyer.strip(), "quantity": quantity,
                  "total_price": round(exhibition["ticket_price"] * quantity, 2),
                  "status": "confirmed"}
        app.config["TICKETS"][tid] = ticket
        return jsonify(dict(ticket)), 201

    @app.get("/tickets")
    def list_tickets():
        items = sorted(app.config["TICKETS"].values(), key=lambda t: t["id"])
        raw = request.args.get("exhibition_id")
        if raw is not None:
            try:
                eid = int(raw)
            except ValueError:
                return err("exhibition_id must be an integer", 400)
            items = [t for t in items if t["exhibition_id"] == eid]
        status = request.args.get("status")
        if status is not None:
            if status not in ("confirmed", "cancelled"):
                return err("status must be confirmed or cancelled", 400)
            items = [t for t in items if t["status"] == status]
        return jsonify([dict(t) for t in items])

    @app.get("/tickets/<int:ticket_id>")
    def fetch_ticket(ticket_id):
        ticket, failure = get_ticket(ticket_id)
        return failure or jsonify(dict(ticket))

    @app.post("/tickets/<int:ticket_id>/cancel")
    def cancel_ticket(ticket_id):
        ticket, failure = get_ticket(ticket_id)
        if failure:
            return failure
        if ticket["status"] != "confirmed":
            return err("ticket has already been cancelled", 409)
        ticket["status"] = "cancelled"
        return jsonify({**ticket, "refund": ticket["total_price"]})

    @app.get("/summary")
    def summary():
        exhibitions = list(app.config["EXHIBITIONS"].values())
        confirmed = [t for t in app.config["TICKETS"].values()
                     if t["status"] == "confirmed"]
        capacity = sum(e["capacity"] for e in exhibitions)
        attendance = sum(t["quantity"] for t in confirmed)
        return jsonify({
            "exhibitions": len(exhibitions),
            "capacity": capacity,
            "attendance": attendance,
            "remaining": remaining_capacity(capacity, attendance),
            "revenue": round(sum(t["total_price"] for t in confirmed), 2),
        })

    return app
