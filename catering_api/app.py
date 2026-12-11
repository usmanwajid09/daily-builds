"""Catering API (Flask, in-memory): event orders with deposits.

Each menu has a per-head price; an order's total is guests x
per-head. A 30% deposit confirms the booking, then the order moves
confirmed -> preparing -> delivered -> completed. Deposits cannot
exceed the total, and an order can only be cancelled before it is
delivered. Revenue reports deposits collected and total booked.

Endpoints: GET /menus, POST/GET /orders (?status=),
GET /orders/<id>, POST /orders/<id>/deposit,
POST /orders/<id>/advance, POST /orders/<id>/cancel,
GET /upcoming, GET /revenue.
"""
from datetime import date

from flask import Flask, jsonify, request

MENUS = {"standard": 18.00, "vegetarian": 20.00, "premium": 32.00}
DEPOSIT_FRACTION = 0.30
STATUSES = ("pending_deposit", "confirmed", "preparing", "delivered",
            "completed", "cancelled")
NEXT_STATUS = {"confirmed": "preparing", "preparing": "delivered",
               "delivered": "completed"}


def order_total(menu, guests):
    """Total for a menu and guest count; raises ValueError if invalid."""
    if menu not in MENUS:
        raise ValueError(f"menu must be one of {sorted(MENUS)}")
    if not isinstance(guests, int) or isinstance(guests, bool) or guests < 1:
        raise ValueError("guests must be a positive integer")
    return round(MENUS[menu] * guests, 2)


def create_app():
    app = Flask(__name__)
    app.config.update(ORDERS={}, NEXT_ORDER_ID=1)

    def err(msg, status):
        return jsonify({"error": msg}), status

    def body():
        data = request.get_json(silent=True)
        return data if isinstance(data, dict) else None

    def get_order(oid):
        item = app.config["ORDERS"].get(oid)
        return (item, None) if item else (None, err(f"order {oid} not found", 404))

    def present(order):
        return {**order,
                "balance_due": round(order["total"] - order["deposit_paid"], 2)}

    @app.get("/menus")
    def menus():
        return jsonify({name: {"per_head": price,
                               "deposit_fraction": DEPOSIT_FRACTION}
                        for name, price in MENUS.items()})

    @app.post("/orders")
    def place_order():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        if not isinstance(data.get("customer"), str) or not data["customer"].strip():
            return err("customer is required and must be a non-empty string", 400)
        event_date = data.get("event_date")
        try:
            parsed = date.fromisoformat(event_date)
        except (TypeError, ValueError):
            return err("event_date is required and must be an ISO date "
                       "(YYYY-MM-DD)", 400)
        try:
            total = order_total(data.get("menu"), data.get("guests"))
        except ValueError as exc:
            return err(str(exc), 400)
        oid = app.config["NEXT_ORDER_ID"]
        app.config["NEXT_ORDER_ID"] += 1
        order = {"id": oid, "customer": data["customer"].strip(),
                 "event_date": parsed.isoformat(), "menu": data["menu"],
                 "guests": data["guests"],
                 "per_head": MENUS[data["menu"]], "total": total,
                 "deposit_due": round(total * DEPOSIT_FRACTION, 2),
                 "deposit_paid": 0.0, "status": "pending_deposit"}
        app.config["ORDERS"][oid] = order
        return jsonify(present(order)), 201

    @app.get("/orders")
    def list_orders():
        items = sorted(app.config["ORDERS"].values(), key=lambda o: o["id"])
        status = request.args.get("status")
        if status is not None:
            if status not in STATUSES:
                return err(f"status must be one of {list(STATUSES)}", 400)
            items = [o for o in items if o["status"] == status]
        return jsonify([present(o) for o in items])

    @app.get("/orders/<int:order_id>")
    def fetch_order(order_id):
        order, failure = get_order(order_id)
        return failure or jsonify(present(order))

    @app.post("/orders/<int:order_id>/deposit")
    def pay_deposit(order_id):
        order, failure = get_order(order_id)
        if failure:
            return failure
        data = body()
        amount = data.get("amount") if data else None
        if (not isinstance(amount, (int, float)) or isinstance(amount, bool)
                or amount <= 0):
            return err("amount is required and must be a positive number", 400)
        if order["status"] in ("cancelled", "completed"):
            return err(f"cannot take a deposit on a {order['status']} order", 409)
        if round(order["deposit_paid"] + amount, 2) > order["total"]:
            return err(f"deposit would exceed the order total "
                       f"({order['total']:.2f})", 409)
        order["deposit_paid"] = round(order["deposit_paid"] + amount, 2)
        if (order["status"] == "pending_deposit"
                and order["deposit_paid"] >= order["deposit_due"]):
            order["status"] = "confirmed"
        return jsonify(present(order))

    @app.post("/orders/<int:order_id>/advance")
    def advance(order_id):
        order, failure = get_order(order_id)
        if failure:
            return failure
        if order["status"] == "pending_deposit":
            return err("deposit due must be paid before the order "
                       "can proceed", 409)
        if order["status"] not in NEXT_STATUS:
            return err(f"a {order['status']} order cannot be advanced", 409)
        order["status"] = NEXT_STATUS[order["status"]]
        return jsonify(present(order))

    @app.post("/orders/<int:order_id>/cancel")
    def cancel(order_id):
        order, failure = get_order(order_id)
        if failure:
            return failure
        if order["status"] not in ("pending_deposit", "confirmed", "preparing"):
            return err(f"a {order['status']} order cannot be cancelled", 409)
        order["status"] = "cancelled"
        return jsonify(present(order))

    @app.get("/upcoming")
    def upcoming():
        items = [o for o in app.config["ORDERS"].values()
                 if o["status"] not in ("cancelled", "completed")]
        items.sort(key=lambda o: (o["event_date"], o["id"]))
        return jsonify([present(o) for o in items])

    @app.get("/revenue")
    def revenue():
        orders = [o for o in app.config["ORDERS"].values()
                  if o["status"] != "cancelled"]
        return jsonify({
            "orders": len(orders),
            "total_booked": round(sum(o["total"] for o in orders), 2),
            "deposits_collected": round(
                sum(o["deposit_paid"] for o in orders), 2),
            "balance_outstanding": round(
                sum(o["total"] - o["deposit_paid"] for o in orders), 2),
        })

    return app
