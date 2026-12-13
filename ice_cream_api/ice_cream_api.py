"""Ice cream shop API: flavours by the scoop, cones, and toppings.

Each flavour has a price per scoop and a stock of scoops. An order is one
cone/cup holding scoops of one or more flavours plus optional toppings;
ordering more scoops than remain (sold out) is rejected with 409. A
bestseller summary ranks flavours by scoops sold.
"""
from flask import Flask, jsonify, request

TOPPINGS = {"sprinkles": 30, "chocolate_sauce": 50, "nuts": 60, "cherry": 40}
CONES = {"cup": 0, "wafer": 20, "sugar": 40}


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _err(message, status=400):
    return jsonify({"error": message}), status


def create_app():
    """Create a Flask app with a fresh in-memory store."""
    app = Flask(__name__)
    flavours, orders = {}, {}
    counters = {"flavour": 0, "order": 0}

    @app.post("/flavours")
    def create_flavour():
        """Add a flavour: {name, price_per_scoop, stock_scoops}."""
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _err("JSON object body required")
        name = data.get("name")
        price, stock = data.get("price_per_scoop"), data.get("stock_scoops", 0)
        if not isinstance(name, str) or not name.strip():
            return _err("name must be a non-empty string")
        if not _is_number(price) or price <= 0:
            return _err("price_per_scoop must be a positive number")
        if not _is_int(stock) or stock < 0:
            return _err("stock_scoops must be a non-negative integer")
        if any(f["name"].lower() == name.strip().lower() for f in flavours.values()):
            return _err(f"flavour '{name.strip()}' already exists", 409)
        counters["flavour"] += 1
        flavour = {"id": counters["flavour"], "name": name.strip(),
                   "price_per_scoop": round(float(price), 2), "stock_scoops": stock,
                   "sold_scoops": 0}
        flavours[flavour["id"]] = flavour
        return jsonify(flavour), 201

    @app.get("/flavours")
    def list_flavours():
        """List all flavours with remaining scoops."""
        return jsonify(list(flavours.values()))

    @app.get("/flavours/<int:flavour_id>")
    def get_flavour(flavour_id):
        """Fetch one flavour by id."""
        if flavour_id not in flavours:
            return _err("flavour not found", 404)
        return jsonify(flavours[flavour_id])

    @app.post("/flavours/<int:flavour_id>/restock")
    def restock(flavour_id):
        """Add scoops to a flavour: {scoops}."""
        if flavour_id not in flavours:
            return _err("flavour not found", 404)
        data = request.get_json(silent=True)
        scoops = data.get("scoops") if isinstance(data, dict) else None
        if not _is_int(scoops) or scoops <= 0:
            return _err("scoops must be a positive integer")
        flavours[flavour_id]["stock_scoops"] += scoops
        return jsonify(flavours[flavour_id])

    @app.get("/menu")
    def menu():
        """Cone and topping price lists."""
        return jsonify({"cones": CONES, "toppings": TOPPINGS})

    @app.post("/orders")
    def create_order():
        """Order a cone: {customer_name, cone_type?, toppings?,
        scoops: [{flavour_id, scoops}]}."""
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _err("JSON object body required")
        customer, scoops = data.get("customer_name"), data.get("scoops")
        cone, toppings = data.get("cone_type", "wafer"), data.get("toppings", [])
        if not isinstance(customer, str) or not customer.strip():
            return _err("customer_name must be a non-empty string")
        if cone not in CONES:
            return _err(f"cone_type must be one of {sorted(CONES)}")
        if (not isinstance(toppings, list)
                or any(t not in TOPPINGS for t in toppings)
                or len(set(toppings)) != len(toppings)):
            return _err(f"toppings must be distinct values from {sorted(TOPPINGS)}")
        if not isinstance(scoops, list) or not scoops:
            return _err("scoops must be a non-empty list")
        wanted = {}
        for entry in scoops:
            if not isinstance(entry, dict):
                return _err("each scoop entry must be an object")
            flavour_id, count = entry.get("flavour_id"), entry.get("scoops")
            if not _is_int(flavour_id):
                return _err("flavour_id must be an integer")
            if flavour_id not in flavours:
                return _err(f"flavour {flavour_id} not found", 404)
            if not _is_int(count) or count <= 0:
                return _err("scoops must be a positive integer")
            wanted[flavour_id] = wanted.get(flavour_id, 0) + count
        for flavour_id, count in wanted.items():
            flavour = flavours[flavour_id]
            if count > flavour["stock_scoops"]:
                return _err(f"'{flavour['name']}' sold out: only "
                            f"{flavour['stock_scoops']} scoops left", 409)
        lines, total = [], float(CONES[cone]) + sum(TOPPINGS[t] for t in toppings)
        for flavour_id, count in wanted.items():
            flavour = flavours[flavour_id]
            flavour["stock_scoops"] -= count
            flavour["sold_scoops"] += count
            line_total = round(flavour["price_per_scoop"] * count, 2)
            total += line_total
            lines.append({"flavour_id": flavour_id, "name": flavour["name"],
                          "scoops": count, "price_per_scoop": flavour["price_per_scoop"],
                          "line_total": line_total})
        counters["order"] += 1
        order = {"id": counters["order"], "customer_name": customer.strip(),
                 "cone_type": cone, "cone_price": CONES[cone], "toppings": toppings,
                 "toppings_total": sum(TOPPINGS[t] for t in toppings),
                 "scoops": lines, "total": round(total, 2), "status": "served"}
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

    @app.post("/orders/<int:order_id>/cancel")
    def cancel_order(order_id):
        """Cancel an order before serving, restoring its scoops."""
        if order_id not in orders:
            return _err("order not found", 404)
        order = orders[order_id]
        if order["status"] != "served":
            return _err(f"order is already {order['status']}", 409)
        for line in order["scoops"]:
            flavour = flavours[line["flavour_id"]]
            flavour["stock_scoops"] += line["scoops"]
            flavour["sold_scoops"] -= line["scoops"]
        order["status"] = "cancelled"
        return jsonify(order)

    @app.get("/summary/bestsellers")
    def bestsellers():
        """Flavours ranked by scoops sold, plus revenue."""
        ranked = sorted(flavours.values(), key=lambda f: (-f["sold_scoops"], f["name"]))
        return jsonify({
            "bestsellers": [{"name": f["name"], "sold_scoops": f["sold_scoops"],
                             "stock_scoops": f["stock_scoops"]} for f in ranked],
            "total_scoops_sold": sum(f["sold_scoops"] for f in flavours.values()),
            "revenue": round(sum(o["total"] for o in orders.values()
                                  if o["status"] == "served"), 2),
        })

    return app
