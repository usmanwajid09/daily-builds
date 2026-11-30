"""Carbon footprint API: log activities, convert to kg CO2e, total by day/week.

Emission factors (kg CO2e per unit) are standard planning estimates:
car 0.21/kg per km, bus 0.089/km, flight 0.255/km, electricity 0.5/kWh,
natural gas 2.0/m3, beef 27/kg, chicken 6.9/kg, waste 0.45/kg.
In-memory Flask REST API; state lives in the app instance from ``create_app()``.
"""

from datetime import datetime, timedelta

from flask import Flask, jsonify, request

DATE_FMT = "%Y-%m-%d"

# category -> (unit, kg CO2e per unit)
FACTORS = {
    "car": ("km", 0.21),
    "bus": ("km", 0.089),
    "flight": ("km", 0.255),
    "electricity": ("kwh", 0.5),
    "natural_gas": ("m3", 2.0),
    "beef": ("kg", 27.0),
    "chicken": ("kg", 6.9),
    "waste": ("kg", 0.45),
}


def _error(message, status):
    return jsonify({"error": message}), status


def _valid_date(value):
    try:
        datetime.strptime(value, DATE_FMT)
        return True
    except (TypeError, ValueError):
        return False


def create_app():
    app = Flask(__name__)
    app.config["activities"] = {}
    app.config["next_id"] = 1

    def next_id():
        nid = app.config["next_id"]
        app.config["next_id"] += 1
        return nid

    @app.route("/factors", methods=["GET"])
    def list_factors():
        return jsonify({k: {"unit": v[0], "kg_co2e_per_unit": v[1]}
                        for k, v in FACTORS.items()})

    @app.route("/activities", methods=["POST"])
    def add_activity():
        data = request.get_json(silent=True) or {}
        category = data.get("category")
        amount = data.get("amount")
        date = data.get("date")
        description = data.get("description", "")
        if not isinstance(category, str) or category.lower() not in FACTORS:
            return _error(f"category must be one of: {', '.join(sorted(FACTORS))}", 400)
        if not isinstance(amount, (int, float)) or isinstance(amount, bool) \
                or amount <= 0:
            return _error("amount must be a positive number", 400)
        if not _valid_date(date):
            return _error("date is required (YYYY-MM-DD)", 400)
        if not isinstance(description, str):
            return _error("description must be a string", 400)
        category = category.lower()
        unit, factor = FACTORS[category]
        aid = next_id()
        activity = {"id": aid, "category": category, "amount": amount,
                    "unit": unit, "date": date,
                    "description": description.strip(),
                    "kg_co2e": round(amount * factor, 3)}
        app.config["activities"][aid] = activity
        return jsonify(activity), 201

    @app.route("/activities", methods=["GET"])
    def list_activities():
        activities = list(app.config["activities"].values())
        category = request.args.get("category")
        date = request.args.get("date")
        if category:
            activities = [a for a in activities if a["category"] == category.lower()]
        if date:
            activities = [a for a in activities if a["date"] == date]
        return jsonify(sorted(activities, key=lambda a: (a["date"], a["id"])))

    @app.route("/activities/<int:activity_id>", methods=["GET"])
    def get_activity(activity_id):
        activity = app.config["activities"].get(activity_id)
        if activity is None:
            return _error(f"activity {activity_id} not found", 404)
        return jsonify(activity)

    @app.route("/activities/<int:activity_id>", methods=["DELETE"])
    def delete_activity(activity_id):
        if activity_id not in app.config["activities"]:
            return _error(f"activity {activity_id} not found", 404)
        del app.config["activities"][activity_id]
        return jsonify({"message": f"activity {activity_id} deleted"})

    def _summary_for(dates):
        selected = [a for a in app.config["activities"].values()
                    if a["date"] in dates]
        total = round(sum(a["kg_co2e"] for a in selected), 3)
        by_category = {}
        for a in selected:
            by_category[a["category"]] = round(
                by_category.get(a["category"], 0) + a["kg_co2e"], 3)
        return {"activity_count": len(selected), "total_kg_co2e": total,
                "by_category": by_category}

    @app.route("/summary/daily", methods=["GET"])
    def daily_summary():
        date = request.args.get("date")
        if not _valid_date(date):
            return _error("query param date is required (YYYY-MM-DD)", 400)
        body = {"date": date}
        body.update(_summary_for({date}))
        return jsonify(body)

    @app.route("/summary/weekly", methods=["GET"])
    def weekly_summary():
        start = request.args.get("start")
        if not _valid_date(start):
            return _error("query param start is required (YYYY-MM-DD, week start)", 400)
        start_date = datetime.strptime(start, DATE_FMT).date()
        dates = {(start_date + timedelta(days=i)).isoformat() for i in range(7)}
        body = {"week_start": start, "week_end": max(dates)}
        body.update(_summary_for(dates))
        return jsonify(body)

    return app


if __name__ == "__main__":
    create_app().run(debug=True)
