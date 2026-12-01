"""Lost & found API: report lost and found items, match found items to lost
reports by description keywords and location, and run a claim workflow.

In-memory Flask REST API. All state lives in the app instance created by
``create_app()``, so every test gets a fresh set of reports.
"""
import re
from datetime import date

from flask import Flask, jsonify, request

KINDS = {"lost", "found"}
FOUND_STATUSES = {"available", "claimed", "returned"}
LOST_STATUSES = {"open", "matched", "resolved"}
# Words too generic to count as a matching keyword.
STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "in", "on", "at", "to", "with",
    "my", "is", "it", "its", "for", "by", "from",
}


def _error(message, status):
    return jsonify({"error": message}), status


def _parse_date(value):
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def _keywords(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if w not in STOPWORDS and len(w) > 1}


def _match_score(lost, found):
    """Score a found item against a lost report: shared keywords plus a
    bonus when the location matches."""
    lost_words = _keywords(lost["name"] + " " + lost["description"])
    found_words = _keywords(found["name"] + " " + found["description"])
    shared = lost_words & found_words
    score = len(shared)
    if lost["location"].strip().lower() == found["location"].strip().lower():
        score += 3
    return score, sorted(shared)


def _public(report):
    return {
        "id": report["id"],
        "kind": report["kind"],
        "name": report["name"],
        "description": report["description"],
        "location": report["location"],
        "person": report["person"],
        "date": report["_date"].isoformat(),
        "status": report["status"],
        "claim_id": report.get("claim_id"),
    }


def create_app():
    app = Flask(__name__)
    app.config["reports"] = {}
    app.config["claims"] = {}
    app.config["next_id"] = {"report": 1, "claim": 1}

    def _next(kind):
        nid = app.config["next_id"][kind]
        app.config["next_id"][kind] += 1
        return nid

    def _report_or_404(report_id):
        report = app.config["reports"].get(report_id)
        if report is None:
            return None, _error(f"report {report_id} not found", 404)
        return report, None

    def _create_report(kind, data):
        name = data.get("name")
        description = data.get("description", "")
        location = data.get("location")
        person = data.get("person")
        report_date = _parse_date(data.get("date")) \
            if data.get("date") else date.today()
        if not isinstance(name, str) or not name.strip():
            return None, _error("name is required and must be a non-empty string", 400)
        if not isinstance(description, str):
            return None, _error("description must be a string", 400)
        if not isinstance(location, str) or not location.strip():
            return None, _error("location is required and must be a non-empty string", 400)
        if not isinstance(person, str) or not person.strip():
            return None, _error("person is required and must be a non-empty string", 400)
        if report_date is None:
            return None, _error("date must be a YYYY-MM-DD date", 400)
        if report_date > date.today():
            return None, _error("date cannot be in the future", 400)
        rid = _next("report")
        report = {
            "id": rid, "kind": kind, "name": name.strip(),
            "description": description.strip(), "location": location.strip(),
            "person": person.strip(), "_date": report_date,
            "status": "open" if kind == "lost" else "available",
            "claim_id": None,
        }
        app.config["reports"][rid] = report
        return report, None

    @app.route("/reports/lost", methods=["POST"])
    def report_lost():
        report, err = _create_report("lost", request.get_json(silent=True) or {})
        if err:
            return err
        return jsonify(_public(report)), 201

    @app.route("/reports/found", methods=["POST"])
    def report_found():
        report, err = _create_report("found", request.get_json(silent=True) or {})
        if err:
            return err
        return jsonify(_public(report)), 201

    @app.route("/reports", methods=["GET"])
    def list_reports():
        reports = [_public(r) for r in app.config["reports"].values()]
        kind = request.args.get("kind")
        if kind:
            if kind not in KINDS:
                return _error("kind must be 'lost' or 'found'", 400)
            reports = [r for r in reports if r["kind"] == kind]
        status = request.args.get("status")
        if status:
            reports = [r for r in reports if r["status"] == status]
        location = request.args.get("location")
        if location:
            reports = [r for r in reports
                       if r["location"].lower() == location.lower()]
        return jsonify(reports)

    @app.route("/reports/<int:report_id>", methods=["GET"])
    def get_report(report_id):
        report, err = _report_or_404(report_id)
        if err:
            return err
        return jsonify(_public(report))

    @app.route("/reports/<int:report_id>", methods=["DELETE"])
    def delete_report(report_id):
        if report_id not in app.config["reports"]:
            return _error(f"report {report_id} not found", 404)
        del app.config["reports"][report_id]
        return jsonify({"message": f"report {report_id} deleted"})

    @app.route("/matches/<int:lost_id>", methods=["GET"])
    def matches_for_lost(lost_id):
        lost, err = _report_or_404(lost_id)
        if err:
            return err
        if lost["kind"] != "lost":
            return _error(f"report {lost_id} is a found report, not a lost report", 400)
        scored = []
        for found in app.config["reports"].values():
            if found["kind"] != "found" or found["status"] != "available":
                continue
            score, shared = _match_score(lost, found)
            if score > 0:
                scored.append({"found_report": _public(found), "score": score,
                               "shared_keywords": shared})
        scored.sort(key=lambda m: (-m["score"], m["found_report"]["id"]))
        return jsonify({"lost_report": _public(lost),
                        "match_count": len(scored), "matches": scored})

    @app.route("/claims", methods=["POST"])
    def create_claim():
        data = request.get_json(silent=True) or {}
        lost_id = data.get("lost_report_id")
        found_id = data.get("found_report_id")
        claimer = data.get("claimer")
        if not isinstance(lost_id, int) or isinstance(lost_id, bool):
            return _error("lost_report_id is required and must be an integer", 400)
        if not isinstance(found_id, int) or isinstance(found_id, bool):
            return _error("found_report_id is required and must be an integer", 400)
        if not isinstance(claimer, str) or not claimer.strip():
            return _error("claimer is required and must be a non-empty string", 400)
        lost, err = _report_or_404(lost_id)
        if err:
            return err
        found, err = _report_or_404(found_id)
        if err:
            return err
        if lost["kind"] != "lost":
            return _error(f"report {lost_id} is not a lost report", 400)
        if found["kind"] != "found":
            return _error(f"report {found_id} is not a found report", 400)
        if found["status"] != "available":
            return _error(f"found report {found_id} is already {found['status']}", 409)
        if lost["status"] != "open":
            return _error(f"lost report {lost_id} is already {lost['status']}", 409)
        score, shared = _match_score(lost, found)
        if score == 0:
            return _error("found item does not match the lost report "
                          "(no shared keywords or location)", 409)
        cid = _next("claim")
        claim = {"id": cid, "lost_report_id": lost_id,
                 "found_report_id": found_id, "claimer": claimer.strip(),
                 "status": "pending", "score": score,
                 "shared_keywords": shared}
        app.config["claims"][cid] = claim
        found["status"] = "claimed"
        found["claim_id"] = cid
        lost["status"] = "matched"
        lost["claim_id"] = cid
        return jsonify(claim), 201

    @app.route("/claims", methods=["GET"])
    def list_claims():
        claims = list(app.config["claims"].values())
        status = request.args.get("status")
        if status:
            claims = [c for c in claims if c["status"] == status]
        return jsonify(claims)

    @app.route("/claims/<int:claim_id>", methods=["GET"])
    def get_claim(claim_id):
        claim = app.config["claims"].get(claim_id)
        if claim is None:
            return _error(f"claim {claim_id} not found", 404)
        return jsonify(claim)

    @app.route("/claims/<int:claim_id>/approve", methods=["POST"])
    def approve_claim(claim_id):
        claim = app.config["claims"].get(claim_id)
        if claim is None:
            return _error(f"claim {claim_id} not found", 404)
        if claim["status"] != "pending":
            return _error(f"claim {claim_id} is already {claim['status']}", 409)
        claim["status"] = "approved"
        found = app.config["reports"][claim["found_report_id"]]
        lost = app.config["reports"][claim["lost_report_id"]]
        found["status"] = "returned"
        lost["status"] = "resolved"
        return jsonify(claim)

    @app.route("/claims/<int:claim_id>/reject", methods=["POST"])
    def reject_claim(claim_id):
        claim = app.config["claims"].get(claim_id)
        if claim is None:
            return _error(f"claim {claim_id} not found", 404)
        if claim["status"] != "pending":
            return _error(f"claim {claim_id} is already {claim['status']}", 409)
        claim["status"] = "rejected"
        found = app.config["reports"][claim["found_report_id"]]
        lost = app.config["reports"][claim["lost_report_id"]]
        found["status"] = "available"
        found["claim_id"] = None
        lost["status"] = "open"
        lost["claim_id"] = None
        return jsonify(claim)

    @app.route("/stats", methods=["GET"])
    def stats():
        reports = list(app.config["reports"].values())
        lost = [r for r in reports if r["kind"] == "lost"]
        found = [r for r in reports if r["kind"] == "found"]
        return jsonify({
            "lost_reports": len(lost),
            "open_lost": sum(1 for r in lost if r["status"] == "open"),
            "found_reports": len(found),
            "available_found": sum(1 for r in found if r["status"] == "available"),
            "returned": sum(1 for r in found if r["status"] == "returned"),
            "claims": len(app.config["claims"]),
            "pending_claims": sum(1 for c in app.config["claims"].values()
                                  if c["status"] == "pending"),
        })

    return app


if __name__ == "__main__":
    create_app().run(debug=True)
