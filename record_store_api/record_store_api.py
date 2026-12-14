"""Record store API: vinyl inventory, genre/artist search, sales, restock.

In-memory store. Selling decrements stock and refuses to oversell (409);
every sale is logged so the shop can report units and revenue.
"""
from flask import Flask, jsonify, request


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
    records, sales = {}, []
    counters = {"record": 0, "sale": 0}

    @app.post("/records")
    def create_record():
        data = _body()
        if data is None:
            return _error("JSON object body required", 400)
        artist = _clean_str(data.get("artist"))
        title = _clean_str(data.get("title"))
        genre = _clean_str(data.get("genre"))
        price, stock = data.get("price"), data.get("stock", 0)
        if artist is None or title is None or genre is None:
            return _error("artist, title and genre must be non-empty strings", 400)
        if not _is_number(price) or price <= 0:
            return _error("price must be a positive number", 400)
        if not _is_int(stock) or stock < 0:
            return _error("stock must be a non-negative integer", 400)
        for existing in records.values():
            if (existing["artist"].lower() == artist.lower()
                    and existing["title"].lower() == title.lower()):
                return _error(f"{artist} - {title} is already in stock; restock it", 409)
        counters["record"] += 1
        record = {"id": counters["record"], "artist": artist, "title": title,
                  "genre": genre, "price": price, "stock": stock}
        records[record["id"]] = record
        return jsonify(record), 201

    @app.get("/records")
    def list_records():
        genre = request.args.get("genre")
        artist = request.args.get("artist")
        in_stock = request.args.get("in_stock")
        if in_stock is not None and in_stock.lower() not in ("true", "false"):
            return _error("in_stock must be true or false", 400)
        result = list(records.values())
        if genre:
            result = [r for r in result if r["genre"].lower() == genre.lower()]
        if artist:
            result = [r for r in result if artist.lower() in r["artist"].lower()]
        if in_stock is not None:
            want = in_stock.lower() == "true"
            result = [r for r in result if (r["stock"] > 0) == want]
        return jsonify(result)

    @app.get("/records/<int:record_id>")
    def get_record(record_id):
        record = records.get(record_id)
        return jsonify(record) if record else _error("record not found", 404)

    @app.get("/genres")
    def list_genres():
        counts = {}
        for record in records.values():
            counts[record["genre"]] = counts.get(record["genre"], 0) + 1
        return jsonify([{"genre": g, "titles": n}
                        for g, n in sorted(counts.items())])

    def _quantity(data):
        if data is None:
            return None, _error("JSON object body required", 400)
        quantity = data.get("quantity", 1)
        if not _is_int(quantity) or quantity <= 0:
            return None, _error("quantity must be a positive integer", 400)
        return quantity, None

    @app.post("/records/<int:record_id>/sell")
    def sell_record(record_id):
        record = records.get(record_id)
        if record is None:
            return _error("record not found", 404)
        quantity, err = _quantity(_body() if request.data else {})
        if err:
            return err
        if quantity > record["stock"]:
            return _error(f"only {record['stock']} in stock, cannot sell {quantity}", 409)
        record["stock"] -= quantity
        counters["sale"] += 1
        sale = {"id": counters["sale"], "record_id": record_id,
                "artist": record["artist"], "title": record["title"],
                "quantity": quantity, "unit_price": record["price"],
                "total": round(quantity * record["price"], 2)}
        sales.append(sale)
        return jsonify({"sale": sale, "stock_remaining": record["stock"]})

    @app.post("/records/<int:record_id>/restock")
    def restock_record(record_id):
        record = records.get(record_id)
        if record is None:
            return _error("record not found", 404)
        quantity, err = _quantity(_body())
        if err:
            return err
        record["stock"] += quantity
        return jsonify(record)

    @app.put("/records/<int:record_id>/price")
    def update_price(record_id):
        record = records.get(record_id)
        if record is None:
            return _error("record not found", 404)
        data = _body()
        if data is None or not _is_number(data.get("price")) or data["price"] <= 0:
            return _error("price must be a positive number", 400)
        record["price"] = data["price"]
        return jsonify(record)

    @app.get("/records/low-stock")
    def low_stock():
        raw = request.args.get("threshold", "2")
        try:
            threshold = int(raw)
        except ValueError:
            return _error("threshold must be an integer", 400)
        if threshold < 0:
            return _error("threshold must be non-negative", 400)
        return jsonify([r for r in records.values() if r["stock"] <= threshold])

    @app.get("/sales")
    def list_sales():
        return jsonify(sales)

    @app.get("/sales/summary")
    def sales_summary():
        return jsonify({"sales": len(sales),
                        "units_sold": sum(s["quantity"] for s in sales),
                        "revenue": round(sum(s["total"] for s in sales), 2)})

    @app.errorhandler(404)
    def not_found(_err):
        return _error("route not found", 404)

    return app
