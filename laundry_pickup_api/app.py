"""Laundry pickup orders API (Flask, in-memory).

Pricing is per kilogram by service. Status flow:
received -> washing -> ready -> delivered (cancel allowed before ready).
Endpoints: POST/GET /orders (?status=&customer=), GET /orders/<id>,
POST /orders/<id>/advance, POST /orders/<id>/cancel, GET /pricing.
"""
from flask import Flask, jsonify, request

RATES = {"wash": 200, "wash_iron": 300, "dry_clean": 500, "iron_only": 120}
FLOW = ["received", "washing", "ready", "delivered"]


def create_app():
    app = Flask(__name__)
    app.config.update(ORDERS={}, NEXT_ID=1)

    def err(msg, status):
        return jsonify({"error": msg}), status

    def body():
        data = request.get_json(silent=True)
        return data if isinstance(data, dict) else None

    def is_num(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool)

    def get_order(order_id):
        order = app.config["ORDERS"].get(order_id)
        return (order, None) if order else (None, err(f"order {order_id} not found", 404))

    @app.get("/pricing")
    def pricing():
        return jsonify({"rates_per_kg": dict(RATES), "currency": "PKR"})

    @app.post("/orders")
    def create_order():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        customer = data.get("customer_name")
        if not isinstance(customer, str) or not customer.strip():
            return err("customer_name is required and must be a non-empty string", 400)
        items = data.get("items")
        if not isinstance(items, int) or isinstance(items, bool) or items <= 0:
            return err("items is required and must be a positive integer", 400)
        weight = data.get("weight_kg")
        if not is_num(weight) or weight <= 0 or weight > 100:
            return err("weight_kg is required and must be a number in (0, 100]", 400)
        service = data.get("service", "wash")
        if service not in RATES:
            return err(f"service must be one of {sorted(RATES)}", 400)
        pickup = data.get("pickup_address", "")
        if not isinstance(pickup, str):
            return err("pickup_address must be a string", 400)
        order_id = app.config["NEXT_ID"]
        app.config["NEXT_ID"] += 1
        order = {"id": order_id, "customer_name": customer.strip(), "items": items,
                 "weight_kg": float(weight), "service": service,
                 "pickup_address": pickup.strip(), "status": "received",
                 "total": round(RATES[service] * float(weight), 2)}
        app.config["ORDERS"][order_id] = order
        return jsonify(dict(order)), 201

    @app.get("/orders")
    def list_orders():
        orders = sorted(app.config["ORDERS"].values(), key=lambda o: o["id"])
        status = request.args.get("status")
        if status is not None:
            if status not in FLOW + ["cancelled"]:
                return err(f"status must be one of {FLOW + ['cancelled']}", 400)
            orders = [o for o in orders if o["status"] == status]
        customer = request.args.get("customer")
        if customer:
            orders = [o for o in orders if customer.lower() in o["customer_name"].lower()]
        return jsonify([dict(o) for o in orders])

    @app.get("/orders/<int:order_id>")
    def fetch_order(order_id):
        order, failure = get_order(order_id)
        return failure or jsonify(dict(order))

    @app.post("/orders/<int:order_id>/advance")
    def advance(order_id):
        order, failure = get_order(order_id)
        if failure:
            return failure
        if order["status"] == "cancelled":
            return err("a cancelled order cannot advance", 409)
        if order["status"] == "delivered":
            return err("order is already delivered", 409)
        order["status"] = FLOW[FLOW.index(order["status"]) + 1]
        return jsonify(dict(order))

    @app.post("/orders/<int:order_id>/cancel")
    def cancel(order_id):
        order, failure = get_order(order_id)
        if failure:
            return failure
        if order["status"] in ("ready", "delivered", "cancelled"):
            return err(f"cannot cancel an order that is {order['status']}", 409)
        order["status"] = "cancelled"
        return jsonify(dict(order))

    return app
