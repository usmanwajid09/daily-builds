"""Pancake house API: menu, stack orders with toppings, status flow, revenue.

In-memory store. A pancake's price is per pancake, so an order costs
``stack_size * pancake price + sum(topping prices)`` (toppings are charged
once per order). Orders flow placed -> cooking -> served; only served
orders count towards daily revenue.
"""
from datetime import date

from flask import Flask, jsonify, request

STATUSES = ("placed", "cooking", "served", "cancelled")
NEXT_STATUS = {"placed": "cooking", "cooking": "served"}
MAX_STACK = 10


def _error(message, status):
    return jsonify({"error": message}), status


def _body():
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else None


def _clean_str(value):
    return value.strip() if isinstance(value, str) and value.strip() else None


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def create_app():
    """Create the Flask app with a fresh in-memory store."""
    app = Flask(__name__)
    pancakes, toppings, orders = {}, {}, {}
    counters = {"pancake": 0, "topping": 0, "order": 0}

    def add_menu_item(store, kind, data):
        name = _clean_str(data.get("name"))
        price = data.get("price")
        if name is None:
            return None, _error("name must be a non-empty string", 400)
        if not _is_number(price) or price <= 0:
            return None, _error("price must be a positive number", 400)
        if any(item["name"].lower() == name.lower() for item in store.values()):
            return None, _error(f"{kind} {name!r} already exists", 409)
        counters[kind] += 1
        item = {"id": counters[kind], "name": name, "price": price}
        store[item["id"]] = item
        return item, None

    @app.get("/menu")
    def get_menu():
        return jsonify({"pancakes": list(pancakes.values()),
                        "toppings": list(toppings.values())})

    @app.post("/menu/pancakes")
    def create_pancake():
        data = _body()
        if data is None:
            return _error("JSON object body required", 400)
        item, err = add_menu_item(pancakes, "pancake", data)
        return err if err else (jsonify(item), 201)

    @app.get("/menu/pancakes")
    def list_pancakes():
        return jsonify(list(pancakes.values()))

    @app.get("/menu/pancakes/<int:pancake_id>")
    def get_pancake(pancake_id):
        item = pancakes.get(pancake_id)
        return jsonify(item) if item else _error("pancake not found", 404)

    @app.post("/menu/toppings")
    def create_topping():
        data = _body()
        if data is None:
            return _error("JSON object body required", 400)
        item, err = add_menu_item(toppings, "topping", data)
        return err if err else (jsonify(item), 201)

    @app.get("/menu/toppings")
    def list_toppings():
        return jsonify(list(toppings.values()))

    @app.get("/menu/toppings/<int:topping_id>")
    def get_topping(topping_id):
        item = toppings.get(topping_id)
        return jsonify(item) if item else _error("topping not found", 404)

    @app.post("/orders")
    def create_order():
        data = _body()
        if data is None:
            return _error("JSON object body required", 400)
        customer = _clean_str(data.get("customer_name"))
        if customer is None:
            return _error("customer_name must be a non-empty string", 400)
        pancake_id = data.get("pancake_id")
        if not _is_int(pancake_id):
            return _error("pancake_id must be an integer", 400)
        pancake = pancakes.get(pancake_id)
        if pancake is None:
            return _error("pancake not found", 404)
        stack = data.get("stack_size", 3)
        if not _is_int(stack) or not 1 <= stack <= MAX_STACK:
            return _error(f"stack_size must be an integer 1-{MAX_STACK}", 400)
        topping_ids = data.get("topping_ids", [])
        if not isinstance(topping_ids, list) or not all(_is_int(t) for t in topping_ids):
            return _error("topping_ids must be a list of integers", 400)
        if len(set(topping_ids)) != len(topping_ids):
            return _error("topping_ids must not contain duplicates", 400)
        chosen = []
        for tid in topping_ids:
            topping = toppings.get(tid)
            if topping is None:
                return _error(f"topping {tid} not found", 404)
            chosen.append(topping)
        counters["order"] += 1
        total = stack * pancake["price"] + sum(t["price"] for t in chosen)
        order = {"id": counters["order"], "customer_name": customer,
                 "pancake_id": pancake_id, "pancake_name": pancake["name"],
                 "stack_size": stack, "topping_ids": topping_ids,
                 "toppings": [t["name"] for t in chosen],
                 "total": round(total, 2), "status": "placed",
                 "date": date.today().isoformat()}
        orders[order["id"]] = order
        return jsonify(order), 201

    @app.get("/orders")
    def list_orders():
        status = request.args.get("status")
        if status is not None and status not in STATUSES:
            return _error(f"status must be one of {', '.join(STATUSES)}", 400)
        result = [o for o in orders.values() if status is None or o["status"] == status]
        return jsonify(result)

    @app.get("/orders/<int:order_id>")
    def get_order(order_id):
        order = orders.get(order_id)
        return jsonify(order) if order else _error("order not found", 404)

    @app.post("/orders/<int:order_id>/advance")
    def advance_order(order_id):
        order = orders.get(order_id)
        if order is None:
            return _error("order not found", 404)
        nxt = NEXT_STATUS.get(order["status"])
        if nxt is None:
            return _error(f"order is {order['status']} and cannot advance", 409)
        order["status"] = nxt
        return jsonify(order)

    @app.post("/orders/<int:order_id>/cancel")
    def cancel_order(order_id):
        order = orders.get(order_id)
        if order is None:
            return _error("order not found", 404)
        if order["status"] != "placed":
            return _error(f"only placed orders can be cancelled, this is {order['status']}", 409)
        order["status"] = "cancelled"
        return jsonify(order)

    @app.get("/revenue/daily")
    def daily_revenue():
        day = request.args.get("date", date.today().isoformat())
        try:
            date.fromisoformat(day)
        except (TypeError, ValueError):
            return _error("date must be YYYY-MM-DD", 400)
        served = [o for o in orders.values()
                  if o["date"] == day and o["status"] == "served"]
        return jsonify({"date": day, "served_orders": len(served),
                        "revenue": round(sum(o["total"] for o in served), 2)})

    @app.errorhandler(404)
    def not_found(_err):
        return _error("route not found", 404)

    return app
