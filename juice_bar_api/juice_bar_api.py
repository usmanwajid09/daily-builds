"""Juice bar API: juices with sizes, orders, and loyalty points.

Sizes scale the base price (small 0.8x, medium 1.0x, large 1.4x).
Registered customers earn 1 loyalty point per full 10 paid and can redeem
points at 1 point = 1 currency unit off a later order. A daily summary
reports revenue and points movement for a given date.
"""
from datetime import date

from flask import Flask, jsonify, request

SIZE_MULTIPLIERS = {"small": 0.8, "medium": 1.0, "large": 1.4}


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _err(message, status=400):
    return jsonify({"error": message}), status


def create_app():
    """Create a Flask app with a fresh in-memory store."""
    app = Flask(__name__)
    juices, customers, orders = {}, {}, {}
    counters = {"juice": 0, "customer": 0, "order": 0}

    @app.post("/juices")
    def create_juice():
        """Add a juice: {name, base_price, ingredients: [str, ...]}."""
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _err("JSON object body required")
        name, price, ingredients = data.get("name"), data.get("base_price"), data.get("ingredients")
        if not isinstance(name, str) or not name.strip():
            return _err("name must be a non-empty string")
        if not _is_number(price) or price <= 0:
            return _err("base_price must be a positive number")
        if (not isinstance(ingredients, list) or not ingredients
                or any(not isinstance(i, str) or not i.strip() for i in ingredients)):
            return _err("ingredients must be a non-empty list of strings")
        if any(j["name"].lower() == name.strip().lower() for j in juices.values()):
            return _err(f"juice '{name.strip()}' already exists", 409)
        counters["juice"] += 1
        juice = {"id": counters["juice"], "name": name.strip(),
                 "base_price": round(float(price), 2),
                 "ingredients": [i.strip() for i in ingredients],
                 "size_prices": {s: round(float(price) * m, 2)
                                 for s, m in SIZE_MULTIPLIERS.items()}}
        juices[juice["id"]] = juice
        return jsonify(juice), 201

    @app.get("/juices")
    def list_juices():
        """List all juices with per-size prices."""
        return jsonify(list(juices.values()))

    @app.get("/juices/<int:juice_id>")
    def get_juice(juice_id):
        """Fetch one juice by id."""
        if juice_id not in juices:
            return _err("juice not found", 404)
        return jsonify(juices[juice_id])

    @app.post("/customers")
    def create_customer():
        """Register a loyalty customer: {name}."""
        data = request.get_json(silent=True)
        name = data.get("name") if isinstance(data, dict) else None
        if not isinstance(name, str) or not name.strip():
            return _err("name must be a non-empty string")
        counters["customer"] += 1
        customer = {"id": counters["customer"], "name": name.strip(), "loyalty_points": 0}
        customers[customer["id"]] = customer
        return jsonify(customer), 201

    @app.get("/customers/<int:customer_id>")
    def get_customer(customer_id):
        """Fetch one customer (including points balance)."""
        if customer_id not in customers:
            return _err("customer not found", 404)
        return jsonify(customers[customer_id])

    @app.post("/orders")
    def create_order():
        """Place an order: {customer_id?, redeem_points?, order_date?,
        items: [{juice_id, size, quantity}]}."""
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _err("JSON object body required")
        items = data.get("items")
        if not isinstance(items, list) or not items:
            return _err("items must be a non-empty list")
        customer_id, redeem = data.get("customer_id"), data.get("redeem_points", 0)
        if customer_id is not None:
            if not _is_int(customer_id):
                return _err("customer_id must be an integer")
            if customer_id not in customers:
                return _err("customer not found", 404)
        if not _is_int(redeem) or redeem < 0:
            return _err("redeem_points must be a non-negative integer")
        if redeem and customer_id is None:
            return _err("redeem_points requires a customer_id")
        order_date = data.get("order_date", date.today().isoformat())
        try:
            date.fromisoformat(order_date)
        except (TypeError, ValueError):
            return _err("order_date must be YYYY-MM-DD")
        lines, subtotal = [], 0.0
        for item in items:
            if not isinstance(item, dict):
                return _err("each item must be an object")
            juice_id, size, qty = item.get("juice_id"), item.get("size", "medium"), item.get("quantity")
            if not _is_int(juice_id):
                return _err("juice_id must be an integer")
            if juice_id not in juices:
                return _err(f"juice {juice_id} not found", 404)
            if size not in SIZE_MULTIPLIERS:
                return _err(f"size must be one of {sorted(SIZE_MULTIPLIERS)}")
            if not _is_int(qty) or qty <= 0:
                return _err("quantity must be a positive integer")
            unit = round(juices[juice_id]["base_price"] * SIZE_MULTIPLIERS[size], 2)
            lines.append({"juice_id": juice_id, "name": juices[juice_id]["name"],
                          "size": size, "quantity": qty, "unit_price": unit,
                          "line_total": round(unit * qty, 2)})
            subtotal += unit * qty
        subtotal = round(subtotal, 2)
        if redeem > subtotal:
            return _err("redeem_points cannot exceed the order subtotal")
        if customer_id is not None and redeem > customers[customer_id]["loyalty_points"]:
            return _err("not enough loyalty points", 409)
        total = round(subtotal - redeem, 2)
        earned = int(total // 10) if customer_id is not None else 0
        if customer_id is not None:
            customers[customer_id]["loyalty_points"] += earned - redeem
        counters["order"] += 1
        order = {"id": counters["order"], "customer_id": customer_id, "items": lines,
                 "subtotal": subtotal, "redeemed_points": redeem, "total": total,
                 "earned_points": earned, "order_date": order_date}
        orders[order["id"]] = order
        return jsonify(order), 201

    @app.get("/orders")
    def list_orders():
        """List all orders."""
        return jsonify(list(orders.values()))

    @app.get("/orders/<int:order_id>")
    def get_order(order_id):
        """Fetch one order by id."""
        if order_id not in orders:
            return _err("order not found", 404)
        return jsonify(orders[order_id])

    @app.get("/summary/daily")
    def daily_summary():
        """Revenue and points for ?date=YYYY-MM-DD (default today)."""
        day = request.args.get("date", date.today().isoformat())
        try:
            date.fromisoformat(day)
        except ValueError:
            return _err("date must be YYYY-MM-DD")
        todays = [o for o in orders.values() if o["order_date"] == day]
        return jsonify({"date": day, "orders": len(todays),
                        "revenue": round(sum(o["total"] for o in todays), 2),
                        "points_earned": sum(o["earned_points"] for o in todays),
                        "points_redeemed": sum(o["redeemed_points"] for o in todays)})

    return app
