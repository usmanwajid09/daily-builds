"""Butcher shop API: cuts sold by weight, stock, and orders.

Cuts carry a price per kilogram and a stock level in kilograms. Orders
request weights of one or more cuts; stock is decremented on ordering,
restored on cancellation, and overselling is rejected with 409.
"""
from flask import Flask, jsonify, request


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _err(message, status=400):
    return jsonify({"error": message}), status


def create_app():
    """Create a Flask app with a fresh in-memory store."""
    app = Flask(__name__)
    cuts, orders = {}, {}
    counters = {"cut": 0, "order": 0}

    @app.post("/cuts")
    def create_cut():
        """Add a cut: {name, price_per_kg, stock_kg} (stock defaults 0)."""
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _err("JSON object body required")
        name, price, stock = data.get("name"), data.get("price_per_kg"), data.get("stock_kg", 0)
        if not isinstance(name, str) or not name.strip():
            return _err("name must be a non-empty string")
        if not _is_number(price) or price <= 0:
            return _err("price_per_kg must be a positive number")
        if not _is_number(stock) or stock < 0:
            return _err("stock_kg must be a non-negative number")
        if any(c["name"].lower() == name.strip().lower() for c in cuts.values()):
            return _err(f"cut '{name.strip()}' already exists", 409)
        counters["cut"] += 1
        cut = {"id": counters["cut"], "name": name.strip(),
               "price_per_kg": round(float(price), 2), "stock_kg": round(float(stock), 3)}
        cuts[cut["id"]] = cut
        return jsonify(cut), 201

    @app.get("/cuts")
    def list_cuts():
        """List all cuts."""
        return jsonify(list(cuts.values()))

    @app.get("/cuts/<int:cut_id>")
    def get_cut(cut_id):
        """Fetch one cut by id."""
        if cut_id not in cuts:
            return _err("cut not found", 404)
        return jsonify(cuts[cut_id])

    @app.post("/cuts/<int:cut_id>/restock")
    def restock(cut_id):
        """Add kilograms to a cut's stock: {kg}."""
        if cut_id not in cuts:
            return _err("cut not found", 404)
        data = request.get_json(silent=True) or {}
        kg = data.get("kg") if isinstance(data, dict) else None
        if not _is_number(kg) or kg <= 0:
            return _err("kg must be a positive number")
        cuts[cut_id]["stock_kg"] = round(cuts[cut_id]["stock_kg"] + float(kg), 3)
        return jsonify(cuts[cut_id])

    @app.post("/orders")
    def create_order():
        """Place an order: {customer_name, items: [{cut_id, weight_kg}]}."""
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _err("JSON object body required")
        customer, items = data.get("customer_name"), data.get("items")
        if not isinstance(customer, str) or not customer.strip():
            return _err("customer_name must be a non-empty string")
        if not isinstance(items, list) or not items:
            return _err("items must be a non-empty list")
        wanted = {}
        for item in items:
            if not isinstance(item, dict):
                return _err("each item must be an object")
            cut_id, weight = item.get("cut_id"), item.get("weight_kg")
            if not isinstance(cut_id, int) or isinstance(cut_id, bool):
                return _err("cut_id must be an integer")
            if cut_id not in cuts:
                return _err(f"cut {cut_id} not found", 404)
            if not _is_number(weight) or weight <= 0:
                return _err("weight_kg must be a positive number")
            wanted[cut_id] = wanted.get(cut_id, 0) + float(weight)
        for cut_id, weight in wanted.items():
            if weight > cuts[cut_id]["stock_kg"] + 1e-9:
                return _err(f"only {cuts[cut_id]['stock_kg']} kg of "
                            f"'{cuts[cut_id]['name']}' in stock", 409)
        lines, total = [], 0.0
        for cut_id, weight in wanted.items():
            cut = cuts[cut_id]
            cut["stock_kg"] = round(cut["stock_kg"] - weight, 3)
            line_total = round(cut["price_per_kg"] * weight, 2)
            total += line_total
            lines.append({"cut_id": cut_id, "name": cut["name"],
                          "weight_kg": round(weight, 3),
                          "price_per_kg": cut["price_per_kg"], "line_total": line_total})
        counters["order"] += 1
        order = {"id": counters["order"], "customer_name": customer.strip(),
                 "items": lines, "total": round(total, 2), "status": "pending"}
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

    def _transition(order_id, target):
        if order_id not in orders:
            return _err("order not found", 404)
        order = orders[order_id]
        if order["status"] != "pending":
            return _err(f"order is already {order['status']}", 409)
        if target == "cancelled":
            for line in order["items"]:
                cut = cuts[line["cut_id"]]
                cut["stock_kg"] = round(cut["stock_kg"] + line["weight_kg"], 3)
        order["status"] = target
        return jsonify(order)

    @app.post("/orders/<int:order_id>/complete")
    def complete_order(order_id):
        """Mark a pending order completed (collected)."""
        return _transition(order_id, "completed")

    @app.post("/orders/<int:order_id>/cancel")
    def cancel_order(order_id):
        """Cancel a pending order and restore its stock."""
        return _transition(order_id, "cancelled")

    @app.get("/summary")
    def summary():
        """Revenue from completed orders, counts, and stock value."""
        return jsonify({
            "completed_orders": sum(1 for o in orders.values() if o["status"] == "completed"),
            "pending_orders": sum(1 for o in orders.values() if o["status"] == "pending"),
            "cancelled_orders": sum(1 for o in orders.values() if o["status"] == "cancelled"),
            "revenue": round(sum(o["total"] for o in orders.values()
                                  if o["status"] == "completed"), 2),
            "stock_value": round(sum(c["price_per_kg"] * c["stock_kg"]
                                      for c in cuts.values()), 2),
        })

    return app
