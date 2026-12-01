"""Asset tracker API: register assets, straight-line depreciation,
assignment to people, and current / portfolio values.

In-memory Flask REST API. All state lives in the app instance created by
``create_app()``, so every test gets a fresh set of assets.
"""
from datetime import date

from flask import Flask, jsonify, request

CATEGORIES = {"laptop", "phone", "furniture", "vehicle", "equipment", "other"}


def _error(message, status):
    return jsonify({"error": message}), status


def _parse_date(value):
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def _years_between(start, end):
    return max(0.0, (end - start).days / 365.0)


def _current_value(asset, as_of):
    """Straight-line depreciation: value falls evenly over the useful life,
    never below zero."""
    years = _years_between(asset["_purchase_date"], as_of)
    per_year = asset["purchase_value"] / asset["useful_life_years"]
    return round(max(0.0, asset["purchase_value"] - per_year * years), 2)


def _public(asset, as_of):
    return {
        "id": asset["id"],
        "name": asset["name"],
        "category": asset["category"],
        "purchase_value": asset["purchase_value"],
        "purchase_date": asset["_purchase_date"].isoformat(),
        "useful_life_years": asset["useful_life_years"],
        "assigned_to": asset["assigned_to"],
        "current_value": _current_value(asset, as_of),
    }


def create_app():
    app = Flask(__name__)
    app.config["assets"] = {}
    app.config["next_id"] = 1

    def _as_of():
        raw = request.args.get("as_of")
        if raw is None:
            return date.today()
        parsed = _parse_date(raw)
        return parsed if parsed is not None else None

    def _asset_or_404(asset_id):
        asset = app.config["assets"].get(asset_id)
        if asset is None:
            return None, _error(f"asset {asset_id} not found", 404)
        return asset, None

    @app.route("/assets", methods=["POST"])
    def create_asset():
        data = request.get_json(silent=True) or {}
        name = data.get("name")
        category = data.get("category", "other")
        purchase_value = data.get("purchase_value")
        purchase_date = _parse_date(data.get("purchase_date"))
        useful_life = data.get("useful_life_years")
        assigned_to = data.get("assigned_to")
        if not isinstance(name, str) or not name.strip():
            return _error("name is required and must be a non-empty string", 400)
        if not isinstance(category, str) or category.lower() not in CATEGORIES:
            return _error(
                f"category must be one of: {', '.join(sorted(CATEGORIES))}", 400)
        if not isinstance(purchase_value, (int, float)) \
                or isinstance(purchase_value, bool) or purchase_value <= 0:
            return _error("purchase_value must be a positive number", 400)
        if purchase_date is None:
            return _error("purchase_date is required as YYYY-MM-DD", 400)
        if purchase_date > date.today():
            return _error("purchase_date cannot be in the future", 400)
        if not isinstance(useful_life, (int, float)) \
                or isinstance(useful_life, bool) or useful_life <= 0:
            return _error("useful_life_years must be a positive number", 400)
        if assigned_to is not None and (not isinstance(assigned_to, str)
                                        or not assigned_to.strip()):
            return _error("assigned_to must be a non-empty string", 400)
        aid = app.config["next_id"]
        app.config["next_id"] += 1
        asset = {
            "id": aid, "name": name.strip(), "category": category.lower(),
            "purchase_value": purchase_value, "_purchase_date": purchase_date,
            "useful_life_years": useful_life,
            "assigned_to": assigned_to.strip() if assigned_to else None,
        }
        app.config["assets"][aid] = asset
        return jsonify(_public(asset, date.today())), 201

    @app.route("/assets", methods=["GET"])
    def list_assets():
        as_of = _as_of()
        if as_of is None:
            return _error("as_of must be a YYYY-MM-DD date", 400)
        assets = [_public(a, as_of) for a in app.config["assets"].values()]
        person = request.args.get("assigned_to")
        if person:
            assets = [a for a in assets if a["assigned_to"] == person]
        category = request.args.get("category")
        if category:
            assets = [a for a in assets if a["category"] == category.lower()]
        return jsonify(assets)

    @app.route("/assets/<int:asset_id>", methods=["GET"])
    def get_asset(asset_id):
        asset, err = _asset_or_404(asset_id)
        if err:
            return err
        as_of = _as_of()
        if as_of is None:
            return _error("as_of must be a YYYY-MM-DD date", 400)
        return jsonify(_public(asset, as_of))

    @app.route("/assets/<int:asset_id>/assign", methods=["POST"])
    def assign_asset(asset_id):
        asset, err = _asset_or_404(asset_id)
        if err:
            return err
        data = request.get_json(silent=True) or {}
        person = data.get("assigned_to")
        if not isinstance(person, str) or not person.strip():
            return _error("assigned_to is required and must be a non-empty string", 400)
        asset["assigned_to"] = person.strip()
        return jsonify(_public(asset, date.today()))

    @app.route("/assets/<int:asset_id>/unassign", methods=["POST"])
    def unassign_asset(asset_id):
        asset, err = _asset_or_404(asset_id)
        if err:
            return err
        asset["assigned_to"] = None
        return jsonify(_public(asset, date.today()))

    @app.route("/assets/<int:asset_id>", methods=["DELETE"])
    def delete_asset(asset_id):
        if asset_id not in app.config["assets"]:
            return _error(f"asset {asset_id} not found", 404)
        del app.config["assets"][asset_id]
        return jsonify({"message": f"asset {asset_id} deleted"})

    @app.route("/portfolio", methods=["GET"])
    def portfolio():
        as_of = _as_of()
        if as_of is None:
            return _error("as_of must be a YYYY-MM-DD date", 400)
        assets = list(app.config["assets"].values())
        total_purchase = round(sum(a["purchase_value"] for a in assets), 2)
        total_current = round(sum(_current_value(a, as_of) for a in assets), 2)
        by_category = {}
        by_person = {}
        for asset in assets:
            value = _current_value(asset, as_of)
            cat = by_category.setdefault(asset["category"],
                                         {"count": 0, "current_value": 0.0})
            cat["count"] += 1
            cat["current_value"] = round(cat["current_value"] + value, 2)
            owner = asset["assigned_to"] or "unassigned"
            who = by_person.setdefault(owner, {"count": 0, "current_value": 0.0})
            who["count"] += 1
            who["current_value"] = round(who["current_value"] + value, 2)
        return jsonify({
            "asset_count": len(assets),
            "total_purchase_value": total_purchase,
            "total_current_value": total_current,
            "total_depreciation": round(total_purchase - total_current, 2),
            "by_category": by_category,
            "by_person": by_person,
        })

    return app


if __name__ == "__main__":
    create_app().run(debug=True)
