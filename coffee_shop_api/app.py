"""Coffee shop menu + orders API built with Flask.

In-memory store, fresh for each app instance (nothing is written to
disk). All responses are JSON. Endpoints:

- ``POST /menu`` — add a menu item
  (``{"name": str, "prices": {"small": number, "medium": number,
  "large": number}}`` — at least one size required)
- ``GET /menu`` — list menu items
- ``GET /menu/<id>`` — one menu item
- ``POST /orders`` — place an order
  (``{"item_id": int, "size": str, "quantity": int}``)
- ``GET /orders`` — list orders
- ``GET /orders/<id>`` — one order
- ``PATCH /orders/<id>/status`` — move an order along
  (``{"status": str}``): placed -> preparing -> ready -> picked_up,
  or placed/preparing -> cancelled
- ``GET /revenue?date=YYYY-MM-DD`` — revenue from picked-up orders
  on that date (defaults to today)
"""
from datetime import date

from flask import Flask, jsonify, request

STATUSES = ["placed", "preparing", "ready", "picked_up"]
NEXT_STATUS = {"placed": "preparing", "preparing": "ready", "ready": "picked_up"}


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _parse_date(text):
    try:
        return date.fromisoformat(text)
    except (ValueError, TypeError):
        return None


def create_app():
    """Return a Flask app with a fresh, empty in-memory coffee store."""
    app = Flask(__name__)
    app.config["MENU"] = {}  # id -> {"id", "name", "prices"}
    app.config["ORDERS"] = {}  # id -> order dict
    app.config["NEXT_MENU_ID"] = 1
    app.config["NEXT_ORDER_ID"] = 1

    def _error(message, status):
        return jsonify({"error": message}), status

    @app.post("/menu")
    def add_menu_item():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("Request body must be a JSON object", 400)
        name = data.get("name")
        prices = data.get("prices")
        if not isinstance(name, str) or not name.strip():
            return _error("name is required and must be a non-empty string", 400)
        if not isinstance(prices, dict) or not prices:
            return _error("prices is required and must be a non-empty object", 400)
        for size, price in prices.items():
            if size not in ("small", "medium", "large"):
                return _error(f"unknown size {size!r}: use small, medium or large", 400)
            if not _is_number(price) or price <= 0:
                return _error(f"price for size {size!r} must be a positive number", 400)
        item_id = app.config["NEXT_MENU_ID"]
        app.config["NEXT_MENU_ID"] += 1
        item = {"id": item_id, "name": name.strip(), "prices": prices}
        app.config["MENU"][item_id] = item
        return jsonify(item), 201

    @app.get("/menu")
    def list_menu():
        return jsonify(list(app.config["MENU"].values()))

    @app.get("/menu/<int:item_id>")
    def get_menu_item(item_id):
        item = app.config["MENU"].get(item_id)
        if item is None:
            return _error(f"menu item {item_id} not found", 404)
        return jsonify(item)

    @app.post("/orders")
    def place_order():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("Request body must be a JSON object", 400)
        item = app.config["MENU"].get(data.get("item_id"))
        if item is None:
            return _error(f"menu item {data.get('item_id')} not found", 404)
        size = data.get("size")
        if size not in item["prices"]:
            return _error(
                f"size {size!r} is not offered for {item['name']!r} "
                f"(available: {sorted(item['prices'])})",
                400,
            )
        quantity = data.get("quantity")
        if not isinstance(quantity, int) or isinstance(quantity, bool) or quantity <= 0:
            return _error("quantity is required and must be a positive integer", 400)
        order_id = app.config["NEXT_ORDER_ID"]
        app.config["NEXT_ORDER_ID"] += 1
        unit_price = item["prices"][size]
        order = {
            "id": order_id,
            "item_id": item["id"],
            "item_name": item["name"],
            "size": size,
            "quantity": quantity,
            "unit_price": unit_price,
            "total": round(unit_price * quantity, 2),
            "status": "placed",
            "date": date.today().isoformat(),
        }
        app.config["ORDERS"][order_id] = order
        return jsonify(order), 201

    @app.get("/orders")
    def list_orders():
        status = request.args.get("status")
        orders = list(app.config["ORDERS"].values())
        if status:
            if status not in STATUSES + ["cancelled"]:
                return _error(f"unknown status {status!r}", 400)
            orders = [o for o in orders if o["status"] == status]
        return jsonify(orders)

    @app.get("/orders/<int:order_id>")
    def get_order(order_id):
        order = app.config["ORDERS"].get(order_id)
        if order is None:
            return _error(f"order {order_id} not found", 404)
        return jsonify(order)

    @app.patch("/orders/<int:order_id>/status")
    def update_order_status(order_id):
        order = app.config["ORDERS"].get(order_id)
        if order is None:
            return _error(f"order {order_id} not found", 404)
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("Request body must be a JSON object", 400)
        new_status = data.get("status")
        current = order["status"]
        if new_status == "cancelled":
            if current not in ("placed", "preparing"):
                return _error(f"cannot cancel an order that is {current}", 400)
        elif new_status != NEXT_STATUS.get(current):
            return _error(
                f"cannot move order from {current!r} to {new_status!r}; "
                f"next step is {NEXT_STATUS.get(current)!r}"
                if current in NEXT_STATUS
                else f"order is already {current!r} and cannot move further",
                400,
            )
        order["status"] = new_status
        return jsonify(order)

    @app.get("/revenue")
    def revenue():
        day = request.args.get("date") or date.today().isoformat()
        if _parse_date(day) is None:
            return _error("date must be a YYYY-MM-DD date", 400)
        picked = [
            o for o in app.config["ORDERS"].values()
            if o["status"] == "picked_up" and o["date"] == day
        ]
        return jsonify({
            "date": day,
            "picked_up_orders": len(picked),
            "revenue": round(sum(o["total"] for o in picked), 2),
        })

    return app
