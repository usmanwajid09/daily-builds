"""Farmers market API (Flask, in-memory): stalls and produce stock.

Endpoints: POST/GET /stalls, GET /stalls/<id>,
POST /stalls/<id>/products, GET /products (?stall_id=),
GET /products/<id>, POST /products/<id>/sell|restock,
GET /low-stock (?threshold=), GET /summary.
Selling more than the stock on hand is rejected with 409.
"""
from flask import Flask, jsonify, request


def is_low_stock(stock, threshold=5):
    """Return True when stock is at or below the low-stock threshold."""
    return stock <= threshold


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def create_app():
    app = Flask(__name__)
    app.config.update(STALLS={}, PRODUCTS={}, NEXT_STALL_ID=1,
                      NEXT_PRODUCT_ID=1, REVENUE=0.0, UNITS_SOLD=0)

    def err(msg, status):
        return jsonify({"error": msg}), status

    def body():
        data = request.get_json(silent=True)
        return data if isinstance(data, dict) else None

    def get_stall(sid):
        item = app.config["STALLS"].get(sid)
        return (item, None) if item else (None, err(f"stall {sid} not found", 404))

    def get_product(pid):
        item = app.config["PRODUCTS"].get(pid)
        return (item, None) if item else (None, err(f"product {pid} not found", 404))

    @app.post("/stalls")
    def create_stall():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        for field in ("name", "vendor"):
            if not isinstance(data.get(field), str) or not data[field].strip():
                return err(f"{field} is required and must be a non-empty string", 400)
        name = data["name"].strip()
        if any(s["name"].lower() == name.lower()
               for s in app.config["STALLS"].values()):
            return err(f"stall '{name}' already exists", 409)
        sid = app.config["NEXT_STALL_ID"]
        app.config["NEXT_STALL_ID"] += 1
        stall = {"id": sid, "name": name, "vendor": data["vendor"].strip()}
        app.config["STALLS"][sid] = stall
        return jsonify(dict(stall)), 201

    @app.get("/stalls")
    def list_stalls():
        return jsonify([dict(s) for s in sorted(
            app.config["STALLS"].values(), key=lambda s: s["id"])])

    @app.get("/stalls/<int:stall_id>")
    def fetch_stall(stall_id):
        stall, failure = get_stall(stall_id)
        return failure or jsonify(dict(stall))

    @app.post("/stalls/<int:stall_id>/products")
    def create_product(stall_id):
        _, failure = get_stall(stall_id)
        if failure:
            return failure
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            return err("name is required and must be a non-empty string", 400)
        price = data.get("price")
        if not _is_number(price) or price <= 0:
            return err("price is required and must be a positive number", 400)
        stock = data.get("stock", 0)
        if not _is_int(stock) or stock < 0:
            return err("stock must be a non-negative integer", 400)
        name = name.strip()
        if any(p["stall_id"] == stall_id and p["name"].lower() == name.lower()
               for p in app.config["PRODUCTS"].values()):
            return err(f"product '{name}' already exists at this stall", 409)
        pid = app.config["NEXT_PRODUCT_ID"]
        app.config["NEXT_PRODUCT_ID"] += 1
        product = {"id": pid, "stall_id": stall_id, "name": name,
                   "price": round(float(price), 2), "stock": stock}
        app.config["PRODUCTS"][pid] = product
        return jsonify(dict(product)), 201

    @app.get("/products")
    def list_products():
        items = sorted(app.config["PRODUCTS"].values(), key=lambda p: p["id"])
        raw = request.args.get("stall_id")
        if raw is not None:
            try:
                sid = int(raw)
            except ValueError:
                return err("stall_id must be an integer", 400)
            items = [p for p in items if p["stall_id"] == sid]
        return jsonify([dict(p) for p in items])

    @app.get("/products/<int:product_id>")
    def fetch_product(product_id):
        product, failure = get_product(product_id)
        return failure or jsonify(dict(product))

    def _quantity(data):
        quantity = data.get("quantity") if data else None
        if not _is_int(quantity) or quantity <= 0:
            return None
        return quantity

    @app.post("/products/<int:product_id>/sell")
    def sell_product(product_id):
        product, failure = get_product(product_id)
        if failure:
            return failure
        quantity = _quantity(body())
        if quantity is None:
            return err("quantity is required and must be a positive integer", 400)
        if quantity > product["stock"]:
            return err(f"only {product['stock']} of '{product['name']}' "
                       "in stock", 409)
        product["stock"] -= quantity
        sale_total = round(product["price"] * quantity, 2)
        app.config["REVENUE"] = round(app.config["REVENUE"] + sale_total, 2)
        app.config["UNITS_SOLD"] += quantity
        return jsonify({**product, "quantity_sold": quantity,
                        "sale_total": sale_total})

    @app.post("/products/<int:product_id>/restock")
    def restock_product(product_id):
        product, failure = get_product(product_id)
        if failure:
            return failure
        quantity = _quantity(body())
        if quantity is None:
            return err("quantity is required and must be a positive integer", 400)
        product["stock"] += quantity
        return jsonify(dict(product))

    @app.get("/low-stock")
    def low_stock():
        raw = request.args.get("threshold", "5")
        try:
            threshold = int(raw)
        except ValueError:
            return err("threshold must be a non-negative integer", 400)
        if threshold < 0:
            return err("threshold must be a non-negative integer", 400)
        items = [dict(p) for p in sorted(app.config["PRODUCTS"].values(),
                                         key=lambda p: (p["stock"], p["id"]))
                 if is_low_stock(p["stock"], threshold)]
        return jsonify(items)

    @app.get("/summary")
    def summary():
        products = list(app.config["PRODUCTS"].values())
        return jsonify({
            "stalls": len(app.config["STALLS"]),
            "products": len(products),
            "total_stock": sum(p["stock"] for p in products),
            "units_sold": app.config["UNITS_SOLD"],
            "revenue": app.config["REVENUE"],
        })

    return app
