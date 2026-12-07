"""REST tailor API built with Flask.

In-memory store, fresh for each app instance. Endpoints:
- GET /prices (price by garment type)
- POST/GET /customers, GET /customers/<id>,
  POST /customers/<id>/measurements (merge/update)
- POST/GET /orders, GET /orders/<id>
- POST /orders/<id>/advance (received->cutting->stitching->ready->delivered)
- POST /orders/<id>/cancel, GET /orders/overdue?as_of=YYYY-MM-DD
"""
from datetime import datetime

from flask import Flask, jsonify, request

GARMENT_PRICES = {"shirt": 1500, "trouser": 1200, "shalwar_kameez": 2500,
                  "waistcoat": 2000, "dress": 5000, "suit": 8000}
FLOW = ["received", "cutting", "stitching", "ready", "delivered"]


def create_app():
    app = Flask(__name__)
    app.config.update(CUSTOMERS={}, ORDERS={}, NEXT_CUSTOMER_ID=1, NEXT_ORDER_ID=1)

    def err(msg, status):
        return jsonify({"error": msg}), status

    def body():
        data = request.get_json(silent=True)
        return data if isinstance(data, dict) else None

    def parse_date(value):
        if not isinstance(value, str):
            return None
        try:
            return datetime.strptime(value, "%Y-%m-%d").date()
        except ValueError:
            return None

    def valid_measurements(value):
        return (isinstance(value, dict) and bool(value) and all(
            isinstance(k, str) and k.strip() and isinstance(v, (int, float))
            and not isinstance(v, bool) and v > 0 for k, v in value.items()))

    def get_customer(cid):
        c = app.config["CUSTOMERS"].get(cid)
        return (c, None) if c else (None, err(f"customer {cid} not found", 404))

    def get_order(oid):
        o = app.config["ORDERS"].get(oid)
        return (o, None) if o else (None, err(f"order {oid} not found", 404))

    @app.get("/prices")
    def prices():
        return jsonify(dict(GARMENT_PRICES))

    @app.post("/customers")
    def create_customer():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            return err("name is required and must be a non-empty string", 400)
        if not valid_measurements(data.get("measurements")):
            return err("measurements is required and must be a non-empty object "
                       "of positive numbers (e.g. {\"chest\": 40, \"waist\": 34})", 400)
        phone = data.get("phone")
        if phone is not None and (not isinstance(phone, str) or not phone.strip()):
            return err("phone must be a non-empty string when given", 400)
        cid = app.config["NEXT_CUSTOMER_ID"]
        app.config["NEXT_CUSTOMER_ID"] += 1
        customer = {"id": cid, "name": name.strip(),
                    "phone": phone.strip() if phone else None,
                    "measurements": dict(data["measurements"])}
        app.config["CUSTOMERS"][cid] = customer
        return jsonify(customer), 201

    @app.get("/customers")
    def list_customers():
        return jsonify(sorted(app.config["CUSTOMERS"].values(), key=lambda x: x["id"]))

    @app.get("/customers/<int:customer_id>")
    def fetch_customer(customer_id):
        customer, e = get_customer(customer_id)
        return e if e else jsonify(customer)

    @app.post("/customers/<int:customer_id>/measurements")
    def update_measurements(customer_id):
        customer, e = get_customer(customer_id)
        if e:
            return e
        data = body()
        if data is None or not valid_measurements(data.get("measurements")):
            return err("measurements is required and must be a non-empty object "
                       "of positive numbers", 400)
        customer["measurements"].update(data["measurements"])
        return jsonify(customer)

    @app.post("/orders")
    def create_order():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        cid = data.get("customer_id")
        if not isinstance(cid, int) or isinstance(cid, bool):
            return err("customer_id is required and must be an integer", 400)
        _, e = get_customer(cid)
        if e:
            return e
        garment = data.get("garment_type")
        if garment not in GARMENT_PRICES:
            return err(f"garment_type must be one of {sorted(GARMENT_PRICES)}", 400)
        if parse_date(data.get("due_date")) is None:
            return err("due_date is required and must be a valid YYYY-MM-DD date", 400)
        qty = data.get("quantity", 1)
        if not isinstance(qty, int) or isinstance(qty, bool) or qty <= 0:
            return err("quantity must be a positive integer", 400)
        oid = app.config["NEXT_ORDER_ID"]
        app.config["NEXT_ORDER_ID"] += 1
        unit = GARMENT_PRICES[garment]
        order = {"id": oid, "customer_id": cid, "garment_type": garment,
                 "quantity": qty, "unit_price": unit, "total_price": unit * qty,
                 "due_date": data["due_date"], "status": "received"}
        app.config["ORDERS"][oid] = order
        return jsonify(order), 201

    @app.get("/orders")
    def list_orders():
        status = request.args.get("status")
        if status is not None and status not in FLOW + ["cancelled"]:
            return err(f"status must be one of {FLOW + ['cancelled']}", 400)
        orders = sorted(app.config["ORDERS"].values(), key=lambda x: x["id"])
        if status:
            orders = [o for o in orders if o["status"] == status]
        raw_cid = request.args.get("customer_id")
        if raw_cid is not None:
            try:
                cid = int(raw_cid)
            except ValueError:
                return err("customer_id must be an integer", 400)
            orders = [o for o in orders if o["customer_id"] == cid]
        return jsonify(orders)

    @app.get("/orders/overdue")
    def overdue():
        as_of = parse_date(request.args.get("as_of"))
        if as_of is None:
            return err("as_of query parameter is required (YYYY-MM-DD)", 400)
        late = [o for o in app.config["ORDERS"].values()
                if o["status"] not in ("delivered", "cancelled")
                and parse_date(o["due_date"]) < as_of]
        return jsonify(sorted(late, key=lambda x: x["due_date"]))

    @app.get("/orders/<int:order_id>")
    def fetch_order(order_id):
        order, e = get_order(order_id)
        return e if e else jsonify(order)

    @app.post("/orders/<int:order_id>/advance")
    def advance(order_id):
        order, e = get_order(order_id)
        if e:
            return e
        if order["status"] not in FLOW[:-1]:
            return err(f"order in status '{order['status']}' cannot be advanced", 409)
        order["status"] = FLOW[FLOW.index(order["status"]) + 1]
        return jsonify(order)

    @app.post("/orders/<int:order_id>/cancel")
    def cancel(order_id):
        order, e = get_order(order_id)
        if e:
            return e
        if order["status"] not in ("received", "cutting"):
            return err(f"order in status '{order['status']}' cannot be cancelled", 409)
        order["status"] = "cancelled"
        return jsonify(order)

    return app
