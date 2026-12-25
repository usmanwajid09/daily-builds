"""Comic shop API: inventory, pull-list subscriptions, orders (Flask).

Comics are single issues (title + issue number) with a copy stock.
Customers keep a *pull list*: a subscription to a series, so when a
new issue of that series is stocked the response names the active
subscribers waiting for it.  Orders are checked in full before any
stock moves, so an order that would oversell any comic is rejected
with 409 and leaves inventory untouched; cancelling restocks.

Validation failures return ``400 {"error": ...}``, unknown comics /
orders / pull lists (and unknown routes) JSON ``404``, and conflicts
(duplicate issue, duplicate active pull list, oversell, double
cancel) ``409``.
"""

from flask import Flask, jsonify, request


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _clean_str(v):
    return v.strip() if isinstance(v, str) and v.strip() else None


def create_app():
    app = Flask(__name__)
    comics, pull_lists, orders = {}, {}, {}
    counters = {"comic": 0, "pull_list": 0, "order": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    @app.errorhandler(404)
    def not_found(_):
        return err("not found", 404)

    # --- comics -----------------------------------------------------
    @app.post("/comics")
    def create_comic():
        data = request.get_json(silent=True) or {}
        title = _clean_str(data.get("title"))
        if title is None:
            return err("title is required", 400)
        issue = data.get("issue_number")
        if not _is_int(issue) or issue < 1:
            return err("issue_number must be a positive integer", 400)
        price = data.get("price")
        if not _is_num(price) or price <= 0:
            return err("price must be positive", 400)
        stock = data.get("stock", 0)
        if not _is_int(stock) or stock < 0:
            return err("stock must be a non-negative integer", 400)
        series = _clean_str(data.get("series")) or title
        publisher = _clean_str(data.get("publisher"))
        if data.get("publisher") is not None and publisher is None:
            return err("publisher must be a non-empty string", 400)
        if any(c["title"].lower() == title.lower()
               and c["issue_number"] == issue for c in comics.values()):
            return err(f"{title} #{issue} is already stocked", 409)
        counters["comic"] += 1
        comic = {"id": counters["comic"], "title": title, "series": series,
                 "issue_number": issue, "publisher": publisher,
                 "price": round(float(price), 2), "stock": stock}
        comics[comic["id"]] = comic
        waiting = [p["customer"] for p in pull_lists.values()
                   if p["status"] == "active"
                   and p["series"].lower() == series.lower()]
        return jsonify({**comic, "pull_list_customers": waiting}), 201

    @app.get("/comics")
    def list_comics():
        result = list(comics.values())
        series = request.args.get("series")
        if series:
            result = [c for c in result
                      if c["series"].lower() == series.lower()]
        if request.args.get("in_stock") in ("1", "true"):
            result = [c for c in result if c["stock"] > 0]
        return jsonify({"comics": result})

    @app.get("/comics/<int:comic_id>")
    def get_comic(comic_id):
        if comic_id not in comics:
            return err("comic not found", 404)
        return jsonify(comics[comic_id])

    @app.post("/comics/<int:comic_id>/restock")
    def restock_comic(comic_id):
        if comic_id not in comics:
            return err("comic not found", 404)
        data = request.get_json(silent=True) or {}
        quantity = data.get("quantity")
        if not _is_int(quantity) or quantity <= 0:
            return err("quantity must be a positive integer", 400)
        comics[comic_id]["stock"] += quantity
        return jsonify(comics[comic_id])

    # --- pull lists -------------------------------------------------
    @app.post("/pull-lists")
    def create_pull_list():
        data = request.get_json(silent=True) or {}
        customer = _clean_str(data.get("customer"))
        if customer is None:
            return err("customer is required", 400)
        series = _clean_str(data.get("series"))
        if series is None:
            return err("series is required", 400)
        if any(p["status"] == "active"
               and p["customer"].lower() == customer.lower()
               and p["series"].lower() == series.lower()
               for p in pull_lists.values()):
            return err(f"{customer} already has {series} on their pull list",
                       409)
        counters["pull_list"] += 1
        entry = {"id": counters["pull_list"], "customer": customer,
                 "series": series, "status": "active"}
        pull_lists[entry["id"]] = entry
        return jsonify(entry), 201

    @app.get("/pull-lists")
    def list_pull_lists():
        result = list(pull_lists.values())
        customer = request.args.get("customer")
        if customer:
            result = [p for p in result
                      if p["customer"].lower() == customer.lower()]
        if request.args.get("status"):
            result = [p for p in result
                      if p["status"] == request.args["status"]]
        return jsonify({"pull_lists": result})

    @app.get("/pull-lists/<int:pull_id>")
    def get_pull_list(pull_id):
        if pull_id not in pull_lists:
            return err("pull list not found", 404)
        entry = pull_lists[pull_id]
        available = [c for c in comics.values()
                     if c["series"].lower() == entry["series"].lower()
                     and c["stock"] > 0]
        return jsonify({**entry, "available_issues": available})

    @app.post("/pull-lists/<int:pull_id>/cancel")
    def cancel_pull_list(pull_id):
        if pull_id not in pull_lists:
            return err("pull list not found", 404)
        entry = pull_lists[pull_id]
        if entry["status"] == "cancelled":
            return err("pull list already cancelled", 409)
        entry["status"] = "cancelled"
        return jsonify(entry)

    # --- orders -----------------------------------------------------
    @app.post("/orders")
    def create_order():
        data = request.get_json(silent=True) or {}
        customer = _clean_str(data.get("customer"))
        if customer is None:
            return err("customer is required", 400)
        items = data.get("items")
        if not isinstance(items, list) or not items:
            return err("items must be a non-empty list", 400)
        wanted = {}
        for item in items:
            if not isinstance(item, dict) or not _is_int(item.get("comic_id")):
                return err("each item needs a comic_id", 400)
            quantity = item.get("quantity")
            if not _is_int(quantity) or quantity <= 0:
                return err("quantity must be a positive integer", 400)
            if item["comic_id"] not in comics:
                return err("comic not found", 404)
            wanted[item["comic_id"]] = wanted.get(item["comic_id"], 0) + quantity
        for comic_id, quantity in wanted.items():
            comic = comics[comic_id]
            if quantity > comic["stock"]:
                return err(
                    f"not enough {comic['title']} #{comic['issue_number']} "
                    f"in stock: {comic['stock']} left", 409)
        lines, total = [], 0.0
        for comic_id, quantity in wanted.items():
            comic = comics[comic_id]
            comic["stock"] -= quantity
            line_total = round(comic["price"] * quantity, 2)
            total += line_total
            lines.append({"comic_id": comic_id, "title": comic["title"],
                          "issue_number": comic["issue_number"],
                          "quantity": quantity, "price": comic["price"],
                          "line_total": line_total})
        counters["order"] += 1
        order = {"id": counters["order"], "customer": customer,
                 "items": lines, "total": round(total, 2),
                 "status": "confirmed"}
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
            comics[line["comic_id"]]["stock"] += line["quantity"]
        order["status"] = "cancelled"
        return jsonify(order)

    @app.get("/summary")
    def summary():
        confirmed = [o for o in orders.values() if o["status"] == "confirmed"]
        return jsonify({
            "comics": len(comics),
            "copies_in_stock": sum(c["stock"] for c in comics.values()),
            "stock_value": round(
                sum(c["stock"] * c["price"] for c in comics.values()), 2),
            "orders": len(confirmed),
            "cancelled_orders": len(orders) - len(confirmed),
            "copies_sold": sum(line["quantity"] for o in confirmed
                               for line in o["items"]),
            "revenue": round(sum(o["total"] for o in confirmed), 2),
            "active_pull_lists": sum(
                1 for p in pull_lists.values() if p["status"] == "active"),
            "pull_lists": len(pull_lists),
        })

    return app
