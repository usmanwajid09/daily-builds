"""Dry cleaners API: garment drop-off, per-type pricing, collection.

In-memory store, fresh on every app start. Each garment type has a fixed
cleaning price; an order totals its garments, moves through
received -> cleaning -> ready -> collected, and anything still uncollected
past its due date shows up as overdue.
"""
import re
from datetime import date

from flask import Flask, jsonify, request

PRICES = {"shirt": 300, "trousers": 400, "dress": 800,
          "suit": 1200, "coat": 1000, "bedding": 900}
STATUSES = ["received", "cleaning", "ready", "collected"]
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _err(message, status=400):
    return jsonify({"error": message}), status


def _body():
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else None


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _valid_date(value):
    if not isinstance(value, str) or not _DATE.match(value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def create_app():
    app = Flask(__name__)
    orders = {}
    counter = {"order": 0}

    @app.get("/prices")
    def prices():
        return jsonify(PRICES)

    @app.post("/orders")
    def create_order():
        data = _body()
        if data is None:
            return _err("JSON object body required")
        customer, garments = data.get("customer_name"), data.get("garments")
        drop_off = data.get("drop_off_date", date.today().isoformat())
        due = data.get("due_date")
        if not isinstance(customer, str) or not customer.strip():
            return _err("customer_name must be a non-empty string")
        if not isinstance(garments, list) or not garments:
            return _err("garments must be a non-empty list")
        if not _valid_date(drop_off):
            return _err("drop_off_date must be a valid YYYY-MM-DD date")
        if due is not None and not _valid_date(due):
            return _err("due_date must be a valid YYYY-MM-DD date")
        if due is not None and due < drop_off:
            return _err("due_date cannot be before drop_off_date")
        lines, total = [], 0
        for garment in garments:
            if not isinstance(garment, dict):
                return _err("each garment must be an object")
            gtype, quantity = garment.get("type"), garment.get("quantity", 1)
            if gtype not in PRICES:
                return _err(f"type must be one of {sorted(PRICES)}")
            if not _is_int(quantity) or quantity <= 0:
                return _err("quantity must be an integer > 0")
            lines.append({"type": gtype, "quantity": quantity,
                          "unit_price": PRICES[gtype],
                          "line_total": PRICES[gtype] * quantity})
            total += PRICES[gtype] * quantity
        counter["order"] += 1
        order = {"id": counter["order"], "customer_name": customer.strip(),
                 "garments": lines,
                 "garment_count": sum(line["quantity"] for line in lines),
                 "total": total, "drop_off_date": drop_off, "due_date": due,
                 "status": "received"}
        orders[order["id"]] = order
        return jsonify(order), 201

    @app.get("/orders")
    def list_orders():
        status = request.args.get("status")
        if status is not None and status not in STATUSES + ["cancelled"]:
            return _err(f"status must be one of {STATUSES + ['cancelled']}")
        return jsonify([o for o in orders.values()
                        if status is None or o["status"] == status])

    @app.get("/orders/overdue")
    def overdue():
        today = request.args.get("today", date.today().isoformat())
        if not _valid_date(today):
            return _err("today must be a valid YYYY-MM-DD date")
        return jsonify([o for o in orders.values()
                        if o["due_date"] is not None and o["due_date"] < today
                        and o["status"] not in ("collected", "cancelled")])

    @app.get("/orders/<int:order_id>")
    def get_order(order_id):
        order = orders.get(order_id)
        return jsonify(order) if order else _err("order not found", 404)

    @app.post("/orders/<int:order_id>/advance")
    def advance(order_id):
        order = orders.get(order_id)
        if not order:
            return _err("order not found", 404)
        if order["status"] not in STATUSES[:-1]:
            return _err(f"cannot advance a {order['status']} order", 409)
        order["status"] = STATUSES[STATUSES.index(order["status"]) + 1]
        return jsonify(order)

    @app.post("/orders/<int:order_id>/cancel")
    def cancel(order_id):
        order = orders.get(order_id)
        if not order:
            return _err("order not found", 404)
        if order["status"] != "received":
            return _err(f"cannot cancel a {order['status']} order", 409)
        order["status"] = "cancelled"
        return jsonify(order)

    @app.get("/revenue")
    def revenue():
        collected = [o for o in orders.values() if o["status"] == "collected"]
        return jsonify({"collected_orders": len(collected),
                        "total_revenue": sum(o["total"] for o in collected)})

    return app
