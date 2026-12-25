"""Kite shop API (Flask): kites rated for wind ranges, stock, orders.

Endpoints:
  POST /kites            add a kite {name, wind_min, wind_max, price, stock}
  GET  /kites?wind=18    kites flyable at that wind speed (km/h), in stock
  GET  /kites/<id>       one kite
  POST /orders           {kite_id, qty, customer} -> decrements stock
  GET  /orders           all orders
  GET  /revenue          total revenue and units sold
"""

from flask import Flask, jsonify, request


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def create_app():
    app = Flask(__name__)
    kites, orders = {}, {}
    counters = {"kite": 0, "order": 0}

    @app.post("/kites")
    def add_kite():
        data = request.get_json(silent=True) or {}
        name = data.get("name")
        wind_min, wind_max = data.get("wind_min"), data.get("wind_max")
        price, stock = data.get("price"), data.get("stock")
        if not isinstance(name, str) or not name.strip():
            return jsonify(error="name is required"), 400
        if not (_is_number(wind_min) and _is_number(wind_max)) or wind_min < 0 or wind_max <= wind_min:
            return jsonify(error="need 0 <= wind_min < wind_max"), 400
        if not _is_number(price) or price <= 0:
            return jsonify(error="price must be positive"), 400
        if not isinstance(stock, int) or isinstance(stock, bool) or stock < 0:
            return jsonify(error="stock must be a non-negative integer"), 400
        counters["kite"] += 1
        kite = {"id": counters["kite"], "name": name.strip(),
                "wind_min": wind_min, "wind_max": wind_max,
                "price": price, "stock": stock}
        kites[kite["id"]] = kite
        return jsonify(kite), 201

    @app.get("/kites")
    def list_kites():
        wind = request.args.get("wind", type=float)
        result = list(kites.values())
        if wind is not None:
            result = [k for k in result
                      if k["wind_min"] <= wind <= k["wind_max"] and k["stock"] > 0]
        return jsonify(kites=result)

    @app.get("/kites/<int:kite_id>")
    def get_kite(kite_id):
        kite = kites.get(kite_id)
        if kite is None:
            return jsonify(error="kite not found"), 404
        return jsonify(kite)

    @app.post("/orders")
    def place_order():
        data = request.get_json(silent=True) or {}
        kite = kites.get(data.get("kite_id"))
        if kite is None:
            return jsonify(error="kite not found"), 404
        qty, customer = data.get("qty"), data.get("customer")
        if not isinstance(qty, int) or isinstance(qty, bool) or qty <= 0:
            return jsonify(error="qty must be a positive integer"), 400
        if not isinstance(customer, str) or not customer.strip():
            return jsonify(error="customer is required"), 400
        if qty > kite["stock"]:
            return jsonify(error="insufficient stock", stock=kite["stock"]), 409
        kite["stock"] -= qty
        counters["order"] += 1
        order = {"id": counters["order"], "kite_id": kite["id"],
                 "customer": customer.strip(), "qty": qty,
                 "total": round(qty * kite["price"], 2)}
        orders[order["id"]] = order
        return jsonify(order), 201

    @app.get("/orders")
    def list_orders():
        return jsonify(orders=list(orders.values()))

    @app.get("/revenue")
    def revenue():
        return jsonify(revenue=round(sum(o["total"] for o in orders.values()), 2),
                       units_sold=sum(o["qty"] for o in orders.values()),
                       orders=len(orders))

    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=True)
