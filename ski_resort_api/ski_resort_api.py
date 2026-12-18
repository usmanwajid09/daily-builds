"""Ski resort API: lifts with open/closed status, lift passes, scans."""
import re
from datetime import date, timedelta

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
STATUSES = ("open", "closed")
CATEGORIES = ("adult", "child", "senior")


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _parse_date(v):
    if not isinstance(v, str) or not DATE_RE.match(v):
        return None
    try:
        return date.fromisoformat(v)
    except ValueError:
        return None


def daily_rate(days, category):
    """Multi-day discount: longer passes cost less per day."""
    if days == 1:
        rate = 60.00
    elif days <= 3:
        rate = 55.00
    elif days <= 7:
        rate = 50.00
    else:
        rate = 45.00
    if category == "child":
        rate *= 0.6
    elif category == "senior":
        rate *= 0.8
    return round(rate, 2)


def create_app():
    app = Flask(__name__)
    lifts, passes = {}, {}
    counters = {"lift": 0, "pass": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    def lift_view(lift):
        return {**lift, "scans": sum(p["scans"] for p in passes.values()
                                     if lift["id"] in p["lifts_used"])}

    @app.post("/lifts")
    def create_lift():
        data = request.get_json(silent=True) or {}
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            return err("name is required", 400)
        if any(l["name"].lower() == name.strip().lower() for l in lifts.values()):
            return err("a lift with that name already exists", 409)
        status = data.get("status", "open")
        if status not in STATUSES:
            return err("status must be open or closed", 400)
        capacity = data.get("capacity_per_hour", 1000)
        if not _is_int(capacity) or not 1 <= capacity <= 10000:
            return err("capacity_per_hour must be 1-10000", 400)
        counters["lift"] += 1
        lift = {"id": counters["lift"], "name": name.strip(), "status": status,
                "difficulty": data.get("difficulty", "blue"),
                "capacity_per_hour": capacity}
        lifts[lift["id"]] = lift
        return jsonify(lift_view(lift)), 201

    @app.get("/lifts")
    def list_lifts():
        items = list(lifts.values())
        status = request.args.get("status")
        if status:
            items = [l for l in items if l["status"] == status]
        return jsonify({"lifts": [lift_view(l) for l in items]})

    @app.get("/lifts/<int:lift_id>")
    def get_lift(lift_id):
        lift = lifts.get(lift_id)
        if not lift:
            return err("lift not found", 404)
        return jsonify(lift_view(lift))

    @app.post("/lifts/<int:lift_id>/status")
    def set_lift_status(lift_id):
        lift = lifts.get(lift_id)
        if not lift:
            return err("lift not found", 404)
        status = (request.get_json(silent=True) or {}).get("status")
        if status not in STATUSES:
            return err("status must be open or closed", 400)
        lift["status"] = status
        return jsonify(lift_view(lift))

    @app.post("/passes")
    def create_pass():
        data = request.get_json(silent=True) or {}
        holder = data.get("holder")
        if not isinstance(holder, str) or not holder.strip():
            return err("holder is required", 400)
        category = data.get("category", "adult")
        if category not in CATEGORIES:
            return err("category must be adult, child or senior", 400)
        days = data.get("days", 1)
        if not _is_int(days) or not 1 <= days <= 14:
            return err("days must be 1-14", 400)
        start = _parse_date(data.get("start_date"))
        if start is None:
            return err("start_date must be YYYY-MM-DD", 400)
        rate = daily_rate(days, category)
        counters["pass"] += 1
        ski_pass = {"id": counters["pass"], "holder": holder.strip(),
                    "category": category, "days": days,
                    "start_date": data["start_date"],
                    "end_date": (start + timedelta(days=days - 1)).isoformat(),
                    "daily_rate": rate, "total": round(rate * days, 2),
                    "scans": 0, "lifts_used": [], "status": "active"}
        passes[ski_pass["id"]] = ski_pass
        return jsonify(ski_pass), 201

    @app.get("/passes")
    def list_passes():
        return jsonify({"passes": list(passes.values())})

    @app.get("/passes/<int:pass_id>")
    def get_pass(pass_id):
        ski_pass = passes.get(pass_id)
        if not ski_pass:
            return err("pass not found", 404)
        return jsonify(ski_pass)

    @app.post("/passes/<int:pass_id>/scan")
    def scan_pass(pass_id):
        ski_pass = passes.get(pass_id)
        if not ski_pass:
            return err("pass not found", 404)
        data = request.get_json(silent=True) or {}
        lift_id = data.get("lift_id")
        if not _is_int(lift_id):
            return err("lift_id must be an integer", 400)
        lift = lifts.get(lift_id)
        if not lift:
            return err("lift not found", 404)
        scan_date = _parse_date(data.get("date"))
        if scan_date is None:
            return err("date must be YYYY-MM-DD", 400)
        if ski_pass["status"] != "active":
            return err("pass is cancelled", 409)
        if lift["status"] != "open":
            return err("lift is closed", 409)
        if not ski_pass["start_date"] <= data["date"] <= ski_pass["end_date"]:
            return err("pass is not valid on that date", 409)
        ski_pass["scans"] += 1
        if lift_id not in ski_pass["lifts_used"]:
            ski_pass["lifts_used"].append(lift_id)
        return jsonify({"pass_id": pass_id, "lift_id": lift_id,
                        "date": data["date"], "valid": True,
                        "scans": ski_pass["scans"]})

    @app.post("/passes/<int:pass_id>/cancel")
    def cancel_pass(pass_id):
        ski_pass = passes.get(pass_id)
        if not ski_pass:
            return err("pass not found", 404)
        if ski_pass["status"] == "cancelled":
            return err("pass already cancelled", 409)
        ski_pass["status"] = "cancelled"
        return jsonify(ski_pass)

    @app.get("/revenue")
    def revenue():
        active = [p for p in passes.values() if p["status"] == "active"]
        by_category = {c: round(sum(p["total"] for p in active
                                     if p["category"] == c), 2) for c in CATEGORIES}
        return jsonify({"total_revenue": round(sum(p["total"] for p in active), 2),
                        "passes_sold": len(active),
                        "pass_days_sold": sum(p["days"] for p in active),
                        "total_scans": sum(p["scans"] for p in active),
                        "by_category": by_category})

    return app
