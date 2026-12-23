"""Brewery API: beers, brew batches, taproom orders and revenue (Flask).

Beers carry a stock of pints; brewing a batch tops the stock up and
taproom orders draw it down.  Orders are checked in full before any
stock moves, so an order that would oversell any beer is rejected with
409 and leaves inventory untouched.  Cancelling an order restocks it.
"""

import re
from datetime import date

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
MAX_ABV = 20.0


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _valid_date(v):
    if not isinstance(v, str) or not DATE_RE.match(v):
        return False
    try:
        date.fromisoformat(v)
        return True
    except ValueError:
        return False


def create_app():
    app = Flask(__name__)
    beers, batches, orders = {}, {}, {}
    counters = {"beer": 0, "batch": 0, "order": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    @app.errorhandler(404)
    def not_found(_):
        return err("not found", 404)

    @app.post("/beers")
    def create_beer():
        data = request.get_json(silent=True) or {}
        if not isinstance(data.get("name"), str) or not data["name"].strip():
            return err("name is required", 400)
        if not isinstance(data.get("style"), str) or not data["style"].strip():
            return err("style is required", 400)
        abv = data.get("abv")
        if not _is_num(abv) or not 0 <= abv <= MAX_ABV:
            return err(f"abv must be 0-{MAX_ABV:g}", 400)
        price = data.get("price_per_pint")
        if not _is_num(price) or price <= 0:
            return err("price_per_pint must be positive", 400)
        stock = data.get("stock_pints", 0)
        if not _is_int(stock) or stock < 0:
            return err("stock_pints must be a non-negative integer", 400)
        if any(b["name"].lower() == data["name"].strip().lower()
               for b in beers.values()):
            return err("beer already exists", 409)
        counters["beer"] += 1
        beer = {"id": counters["beer"], "name": data["name"].strip(),
                "style": data["style"].strip(), "abv": float(abv),
                "price_per_pint": round(float(price), 2),
                "stock_pints": stock}
        beers[beer["id"]] = beer
        return jsonify(beer), 201

    @app.get("/beers")
    def list_beers():
        return jsonify({"beers": list(beers.values())})

    @app.get("/beers/<int:beer_id>")
    def get_beer(beer_id):
        if beer_id not in beers:
            return err("beer not found", 404)
        return jsonify(beers[beer_id])

    @app.post("/batches")
    def create_batch():
        data = request.get_json(silent=True) or {}
        beer_id = data.get("beer_id")
        if not _is_int(beer_id):
            return err("beer_id is required", 400)
        if beer_id not in beers:
            return err("beer not found", 404)
        volume = data.get("volume_pints")
        if not _is_int(volume) or volume <= 0:
            return err("volume_pints must be a positive integer", 400)
        brew_date = data.get("brew_date")
        if brew_date is not None and not _valid_date(brew_date):
            return err("brew_date must be YYYY-MM-DD", 400)
        counters["batch"] += 1
        batch = {"id": counters["batch"], "beer_id": beer_id,
                 "volume_pints": volume, "brew_date": brew_date}
        batches[batch["id"]] = batch
        beers[beer_id]["stock_pints"] += volume
        return jsonify({**batch,
                        "stock_pints": beers[beer_id]["stock_pints"]}), 201

    @app.get("/batches")
    def list_batches():
        return jsonify({"batches": list(batches.values())})

    @app.post("/orders")
    def create_order():
        data = request.get_json(silent=True) or {}
        if not isinstance(data.get("customer"), str) \
                or not data["customer"].strip():
            return err("customer is required", 400)
        items = data.get("items")
        if not isinstance(items, list) or not items:
            return err("items must be a non-empty list", 400)
        wanted = {}
        for item in items:
            if not isinstance(item, dict) or not _is_int(item.get("beer_id")):
                return err("each item needs a beer_id", 400)
            pints = item.get("pints")
            if not _is_int(pints) or pints <= 0:
                return err("pints must be a positive integer", 400)
            if item["beer_id"] not in beers:
                return err("beer not found", 404)
            wanted[item["beer_id"]] = wanted.get(item["beer_id"], 0) + pints
        for beer_id, pints in wanted.items():
            if pints > beers[beer_id]["stock_pints"]:
                return err(f"not enough {beers[beer_id]['name']} in stock: "
                           f"{beers[beer_id]['stock_pints']} pints left", 409)
        lines, total = [], 0.0
        for beer_id, pints in wanted.items():
            beer = beers[beer_id]
            beer["stock_pints"] -= pints
            line_total = round(beer["price_per_pint"] * pints, 2)
            total += line_total
            lines.append({"beer_id": beer_id, "name": beer["name"],
                          "pints": pints,
                          "price_per_pint": beer["price_per_pint"],
                          "line_total": line_total})
        counters["order"] += 1
        order = {"id": counters["order"],
                 "customer": data["customer"].strip(), "items": lines,
                 "total": round(total, 2), "status": "confirmed"}
        orders[order["id"]] = order
        return jsonify(order), 201

    @app.get("/orders")
    def list_orders():
        return jsonify({"orders": list(orders.values())})

    @app.get("/orders/<int:order_id>")
    def get_order(order_id):
        if order_id not in orders:
            return err("order not found", 404)
        return jsonify(orders[order_id])

    @app.post("/orders/<int:order_id>/cancel")
    def cancel_order(order_id):
        if order_id not in orders:
            return err("order not found", 404)
        order = orders[order_id]
        if order["status"] == "cancelled":
            return err("order already cancelled", 409)
        for line in order["items"]:
            beers[line["beer_id"]]["stock_pints"] += line["pints"]
        order["status"] = "cancelled"
        return jsonify(order)

    @app.get("/summary")
    def summary():
        confirmed = [o for o in orders.values() if o["status"] == "confirmed"]
        return jsonify({
            "beers": len(beers),
            "batches": len(batches),
            "orders": len(confirmed),
            "cancelled_orders": len(orders) - len(confirmed),
            "pints_sold": sum(line["pints"] for o in confirmed
                              for line in o["items"]),
            "revenue": round(sum(o["total"] for o in confirmed), 2),
            "stock_pints": sum(b["stock_pints"] for b in beers.values()),
            "stock_value": round(sum(b["stock_pints"] * b["price_per_pint"]
                                     for b in beers.values()), 2),
        })

    return app
