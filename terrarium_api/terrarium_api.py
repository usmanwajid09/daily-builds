"""Terrarium shop API (Flask): terrariums for sale plus moisture care.

Endpoints:
  POST /terrariums               {name, size_litres, price, stock, humidity}
  GET  /terrariums?max_price=..  list (optionally price-filtered)
  GET  /terrariums/<id>
  POST /terrariums/<id>/mist     {ml} raises moisture (capped at 100%)
  GET  /needs-misting?threshold=40   terrariums below the moisture threshold
  POST /orders                   {terrarium_id, qty, customer}
  GET  /revenue
Moisture starts at the terrarium's target humidity.
"""

from flask import Flask, jsonify, request


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def create_app():
    app = Flask(__name__)
    terrariums, orders = {}, {}
    counters = {"terrarium": 0, "order": 0}

    @app.post("/terrariums")
    def add_terrarium():
        data = request.get_json(silent=True) or {}
        name, size = data.get("name"), data.get("size_litres")
        price, stock, humidity = data.get("price"), data.get("stock"), data.get("humidity")
        if not isinstance(name, str) or not name.strip():
            return jsonify(error="name is required"), 400
        if not _is_number(size) or size <= 0:
            return jsonify(error="size_litres must be positive"), 400
        if not _is_number(price) or price <= 0:
            return jsonify(error="price must be positive"), 400
        if not isinstance(stock, int) or isinstance(stock, bool) or stock < 0:
            return jsonify(error="stock must be a non-negative integer"), 400
        if not _is_number(humidity) or not 0 <= humidity <= 100:
            return jsonify(error="humidity must be between 0 and 100"), 400
        counters["terrarium"] += 1
        t = {"id": counters["terrarium"], "name": name.strip(),
             "size_litres": size, "price": price, "stock": stock,
             "humidity": humidity, "moisture": float(humidity)}
        terrariums[t["id"]] = t
        return jsonify(t), 201

    @app.get("/terrariums")
    def list_terrariums():
        max_price = request.args.get("max_price", type=float)
        result = list(terrariums.values())
        if max_price is not None:
            result = [t for t in result if t["price"] <= max_price]
        return jsonify(terrariums=result)

    @app.get("/terrariums/<int:tid>")
    def get_terrarium(tid):
        t = terrariums.get(tid)
        if t is None:
            return jsonify(error="terrarium not found"), 404
        return jsonify(t)

    @app.post("/terrariums/<int:tid>/mist")
    def mist(tid):
        t = terrariums.get(tid)
        if t is None:
            return jsonify(error="terrarium not found"), 404
        ml = (request.get_json(silent=True) or {}).get("ml")
        if not _is_number(ml) or ml <= 0:
            return jsonify(error="ml must be positive"), 400
        # 10 ml of misting raises moisture by ~5 points in a small terrarium,
        # scaled down for larger volumes.
        gain = ml * 0.5 * (5.0 / max(t["size_litres"], 1.0))
        t["moisture"] = round(min(100.0, t["moisture"] + gain), 2)
        return jsonify(t)

    @app.get("/needs-misting")
    def needs_misting():
        threshold = request.args.get("threshold", default=40.0, type=float)
        dry = [t for t in terrariums.values() if t["moisture"] < threshold]
        return jsonify(threshold=threshold, terrariums=dry)

    @app.post("/orders")
    def place_order():
        data = request.get_json(silent=True) or {}
        t = terrariums.get(data.get("terrarium_id"))
        if t is None:
            return jsonify(error="terrarium not found"), 404
        qty, customer = data.get("qty"), data.get("customer")
        if not isinstance(qty, int) or isinstance(qty, bool) or qty <= 0:
            return jsonify(error="qty must be a positive integer"), 400
        if not isinstance(customer, str) or not customer.strip():
            return jsonify(error="customer is required"), 400
        if qty > t["stock"]:
            return jsonify(error="insufficient stock", stock=t["stock"]), 409
        t["stock"] -= qty
        counters["order"] += 1
        order = {"id": counters["order"], "terrarium_id": t["id"],
                 "customer": customer.strip(), "qty": qty,
                 "total": round(qty * t["price"], 2)}
        orders[order["id"]] = order
        return jsonify(order), 201

    @app.get("/revenue")
    def revenue():
        return jsonify(revenue=round(sum(o["total"] for o in orders.values()), 2),
                       units_sold=sum(o["qty"] for o in orders.values()),
                       orders=len(orders))

    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=True)
