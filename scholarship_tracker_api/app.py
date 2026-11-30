"""Scholarship tracker API: scholarships, deadlines, status pipeline.

Statuses: saved -> applied -> interview -> offer, or rejected at any point.
In-memory Flask REST API; state lives in the app instance from ``create_app()``.
"""

from datetime import date, datetime, timedelta

from flask import Flask, jsonify, request

DATE_FMT = "%Y-%m-%d"
STATUSES = ["saved", "applied", "interview", "offer", "rejected"]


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
    app.config["scholarships"] = {}
    app.config["next_id"] = 1

    def next_id():
        nid = app.config["next_id"]
        app.config["next_id"] += 1
        return nid

    @app.route("/scholarships", methods=["POST"])
    def create_scholarship():
        data = request.get_json(silent=True) or {}
        name = data.get("name")
        provider = data.get("provider")
        amount = data.get("amount")
        deadline = data.get("deadline")
        status = data.get("status", "saved")
        if not isinstance(name, str) or not name.strip():
            return _error("name is required and must be a non-empty string", 400)
        if not isinstance(provider, str) or not provider.strip():
            return _error("provider is required and must be a non-empty string", 400)
        if not isinstance(amount, (int, float)) or isinstance(amount, bool) \
                or amount < 0:
            return _error("amount is required and must be a non-negative number", 400)
        if not _valid_date(deadline):
            return _error("deadline is required (YYYY-MM-DD)", 400)
        if not isinstance(status, str) or status.lower() not in STATUSES:
            return _error(f"status must be one of: {', '.join(STATUSES)}", 400)
        sid = next_id()
        scholarship = {"id": sid, "name": name.strip(),
                       "provider": provider.strip(), "amount": amount,
                       "deadline": deadline, "status": status.lower()}
        app.config["scholarships"][sid] = scholarship
        return jsonify(scholarship), 201

    @app.route("/scholarships", methods=["GET"])
    def list_scholarships():
        items = list(app.config["scholarships"].values())
        status = request.args.get("status")
        if status:
            if status.lower() not in STATUSES:
                return _error(f"status must be one of: {', '.join(STATUSES)}", 400)
            items = [s for s in items if s["status"] == status.lower()]
        return jsonify(sorted(items, key=lambda s: s["deadline"]))

    @app.route("/scholarships/<int:scholarship_id>", methods=["GET"])
    def get_scholarship(scholarship_id):
        item = app.config["scholarships"].get(scholarship_id)
        if item is None:
            return _error(f"scholarship {scholarship_id} not found", 404)
        return jsonify(item)

    @app.route("/scholarships/<int:scholarship_id>/status", methods=["PATCH"])
    def update_status(scholarship_id):
        item = app.config["scholarships"].get(scholarship_id)
        if item is None:
            return _error(f"scholarship {scholarship_id} not found", 404)
        data = request.get_json(silent=True) or {}
        status = data.get("status")
        if not isinstance(status, str) or status.lower() not in STATUSES:
            return _error(f"status must be one of: {', '.join(STATUSES)}", 400)
        item["status"] = status.lower()
        return jsonify(item)

    @app.route("/scholarships/<int:scholarship_id>", methods=["DELETE"])
    def delete_scholarship(scholarship_id):
        if scholarship_id not in app.config["scholarships"]:
            return _error(f"scholarship {scholarship_id} not found", 404)
        del app.config["scholarships"][scholarship_id]
        return jsonify({"message": f"scholarship {scholarship_id} deleted"})

    @app.route("/summary", methods=["GET"])
    def summary():
        items = list(app.config["scholarships"].values())
        counts = {s: 0 for s in STATUSES}
        for item in items:
            counts[item["status"]] += 1
        total_value = sum(s["amount"] for s in items if s["status"] == "offer")
        return jsonify({"total": len(items), "counts_by_status": counts,
                        "total_offer_value": total_value})

    @app.route("/upcoming", methods=["GET"])
    def upcoming():
        try:
            days = int(request.args.get("days", 30))
        except ValueError:
            return _error("days must be an integer", 400)
        if days < 0:
            return _error("days must be a non-negative integer", 400)
        today = date.today()
        cutoff = today + timedelta(days=days)
        items = [s for s in app.config["scholarships"].values()
                 if today.isoformat() <= s["deadline"] <= cutoff.isoformat()]
        items.sort(key=lambda s: s["deadline"])
        return jsonify(items)

    return app


if __name__ == "__main__":
    create_app().run(debug=True)
