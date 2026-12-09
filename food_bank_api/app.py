"""Food bank API (Flask, in-memory): donations, inventory and parcels.

Endpoints: POST/GET /donations, GET /inventory, GET /low-stock
(?threshold=), GET /expiring-soon (?as_of=&days=), POST/GET /parcels,
GET /parcels/<id>. Parcels deduct stock FIFO by earliest expiry and
never hand out lots already expired on the distribution date.
"""
from datetime import date, datetime, timedelta

from flask import Flask, jsonify, request


def _parse_date(value):
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except (TypeError, ValueError):
        return None


def create_app():
    app = Flask(__name__)
    app.config.update(LOTS={}, PARCELS={}, NEXT_LOT_ID=1, NEXT_PARCEL_ID=1)

    def err(msg, status):
        return jsonify({"error": msg}), status

    def body():
        data = request.get_json(silent=True)
        return data if isinstance(data, dict) else None

    def inventory():
        grouped = {}
        for lot in app.config["LOTS"].values():
            if lot["quantity"] <= 0:
                continue
            entry = grouped.setdefault(lot["item"], {"item": lot["item"], "quantity": 0,
                                                     "earliest_expiry": lot["expiry_date"]})
            entry["quantity"] += lot["quantity"]
            entry["earliest_expiry"] = min(entry["earliest_expiry"], lot["expiry_date"])
        return [grouped[name] for name in sorted(grouped, key=str.lower)]

    @app.post("/donations")
    def create_donation():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        item = data.get("item")
        if not isinstance(item, str) or not item.strip():
            return err("item is required and must be a non-empty string", 400)
        quantity = data.get("quantity")
        if not isinstance(quantity, int) or isinstance(quantity, bool) or quantity <= 0:
            return err("quantity is required and must be a positive integer", 400)
        expiry = data.get("expiry_date")
        if _parse_date(expiry) is None:
            return err("expiry_date is required and must be YYYY-MM-DD", 400)
        donor = data.get("donor", "anonymous")
        if not isinstance(donor, str) or not donor.strip():
            return err("donor must be a non-empty string", 400)
        lot_id = app.config["NEXT_LOT_ID"]
        app.config["NEXT_LOT_ID"] += 1
        lot = {"id": lot_id, "item": item.strip(), "quantity": quantity,
               "expiry_date": expiry, "donor": donor.strip()}
        app.config["LOTS"][lot_id] = lot
        return jsonify(dict(lot)), 201

    @app.get("/donations")
    def list_donations():
        return jsonify([dict(lot) for lot in sorted(app.config["LOTS"].values(),
                                                    key=lambda lot: lot["id"])])

    @app.get("/inventory")
    def get_inventory():
        return jsonify(inventory())

    @app.get("/low-stock")
    def low_stock():
        raw = request.args.get("threshold", "10")
        try:
            threshold = int(raw)
        except ValueError:
            return err("threshold must be an integer", 400)
        if threshold < 0:
            return err("threshold must be non-negative", 400)
        return jsonify([e for e in inventory() if e["quantity"] <= threshold])

    @app.get("/expiring-soon")
    def expiring_soon():
        as_of_raw = request.args.get("as_of", date.today().isoformat())
        as_of = _parse_date(as_of_raw)
        if as_of is None:
            return err("as_of must be YYYY-MM-DD", 400)
        try:
            days = int(request.args.get("days", "7"))
        except ValueError:
            return err("days must be an integer", 400)
        if days < 0:
            return err("days must be non-negative", 400)
        horizon = as_of + timedelta(days=days)
        result = []
        for lot in sorted(app.config["LOTS"].values(), key=lambda lot: lot["expiry_date"]):
            expiry = _parse_date(lot["expiry_date"])
            if lot["quantity"] > 0 and expiry <= horizon:
                result.append({**lot, "expired": expiry < as_of,
                               "days_until_expiry": (expiry - as_of).days})
        return jsonify(result)

    @app.post("/parcels")
    def create_parcel():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        recipient = data.get("recipient")
        if not isinstance(recipient, str) or not recipient.strip():
            return err("recipient is required and must be a non-empty string", 400)
        items = data.get("items")
        if not isinstance(items, list) or not items:
            return err("items is required and must be a non-empty list", 400)
        dist_raw = data.get("date", date.today().isoformat())
        dist_date = _parse_date(dist_raw)
        if dist_date is None:
            return err("date must be YYYY-MM-DD", 400)
        wanted = {}
        for entry in items:
            if not isinstance(entry, dict):
                return err("each item must be an object with item and quantity", 400)
            name, qty = entry.get("item"), entry.get("quantity")
            if not isinstance(name, str) or not name.strip():
                return err("each item needs a non-empty item name", 400)
            if not isinstance(qty, int) or isinstance(qty, bool) or qty <= 0:
                return err("each item quantity must be a positive integer", 400)
            wanted[name.strip()] = wanted.get(name.strip(), 0) + qty
        # Check usable (unexpired) stock before deducting anything.
        plans = {}
        for name, qty in wanted.items():
            lots = sorted((lot for lot in app.config["LOTS"].values()
                           if lot["item"].lower() == name.lower() and lot["quantity"] > 0
                           and _parse_date(lot["expiry_date"]) >= dist_date),
                          key=lambda lot: lot["expiry_date"])
            if sum(lot["quantity"] for lot in lots) < qty:
                return err(f"insufficient unexpired stock for '{name}'", 409)
            plans[name] = lots
        for name, qty in wanted.items():
            remaining = qty
            for lot in plans[name]:
                take = min(remaining, lot["quantity"])
                lot["quantity"] -= take
                remaining -= take
                if remaining == 0:
                    break
        parcel_id = app.config["NEXT_PARCEL_ID"]
        app.config["NEXT_PARCEL_ID"] += 1
        parcel = {"id": parcel_id, "recipient": recipient.strip(), "date": dist_raw,
                  "items": [{"item": name, "quantity": qty} for name, qty in wanted.items()]}
        app.config["PARCELS"][parcel_id] = parcel
        return jsonify({**parcel, "items": [dict(i) for i in parcel["items"]]}), 201

    @app.get("/parcels")
    def list_parcels():
        return jsonify([{**p, "items": [dict(i) for i in p["items"]]}
                        for p in sorted(app.config["PARCELS"].values(), key=lambda p: p["id"])])

    @app.get("/parcels/<int:parcel_id>")
    def fetch_parcel(parcel_id):
        parcel = app.config["PARCELS"].get(parcel_id)
        if not parcel:
            return err(f"parcel {parcel_id} not found", 404)
        return jsonify({**parcel, "items": [dict(i) for i in parcel["items"]]})

    return app
