"""Flask crowdfunding API.

In-memory store, fresh for each app instance (nothing is written to
disk). All responses are JSON. Endpoints:

- ``POST /campaigns`` — create a campaign (``{"title": str,
  "description": str?, "goal": number > 0, "deadline": str (ISO 8601
  datetime, in the future)}``); new campaigns start ``active`` with
  ``raised`` 0
- ``GET /campaigns`` — list campaigns; ``?status=`` filter
  (``active`` | ``funded`` | ``expired``)
- ``GET /campaigns/<id>`` — fetch one campaign
- ``POST /campaigns/<id>/pledges`` — pledge (``{"backer": str,
  "amount": number > 0}``); rejected when the campaign is funded
  (409), expired (409), or the pledge exceeds the remaining amount
  (400)
- ``GET /campaigns/<id>/pledges`` — list pledges for a campaign,
  newest first

Status rules: a campaign is ``funded`` once ``raised`` reaches its
``goal``; a campaign whose deadline has passed is reported as
``expired`` (computed at read time, and the stored status is flipped
when a pledge is attempted after the deadline). A funded campaign
stays ``funded`` even after its deadline passes.

A campaign is ``{"id": int, "title": str, "description": str,
"goal": number, "deadline": str, "raised": number, "status": str,
"percent_funded": float}``. A pledge is ``{"id": int, "backer": str,
"amount": number, "pledged_at": str}`` (``pledged_at`` is the UTC
time the pledge was recorded, ISO 8601).
"""
from datetime import datetime, timezone

from flask import Flask, jsonify, request

STATUSES = ("active", "funded", "expired")


def create_app():
    """Return a Flask app with a fresh, empty in-memory campaign store."""
    app = Flask(__name__)
    app.config["CAMPAIGNS"] = {}
    app.config["NEXT_CAMPAIGN_ID"] = 1
    app.config["NEXT_PLEDGE_ID"] = 1

    def _error(message, status):
        return jsonify({"error": message}), status

    def _parse_deadline(value):
        """Parse an ISO 8601 datetime string, returning an aware datetime.

        Returns ``None`` when the value is not a parseable datetime
        string. Naive datetimes are treated as UTC.
        """
        if not isinstance(value, str):
            return None
        text = value.strip()
        if not text:
            return None
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed

    def _is_expired(campaign):
        return _parse_deadline(campaign["deadline"]) <= datetime.now(timezone.utc)

    def _effective_status(campaign):
        if campaign["status"] == "funded":
            return "funded"
        if _is_expired(campaign):
            return "expired"
        return "active"

    def _serialize(campaign):
        return {
            "id": campaign["id"],
            "title": campaign["title"],
            "description": campaign["description"],
            "goal": campaign["goal"],
            "deadline": campaign["deadline"],
            "raised": campaign["raised"],
            "status": _effective_status(campaign),
            "percent_funded": round(
                campaign["raised"] / campaign["goal"] * 100, 2
            ),
        }

    def _get_campaign(campaign_id):
        campaign = app.config["CAMPAIGNS"].get(campaign_id)
        if campaign is None:
            return None, _error(f"campaign {campaign_id} not found", 404)
        return campaign, None

    def _valid_amount(value):
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and value > 0
        )

    @app.post("/campaigns")
    def create_campaign():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("request body must be a JSON object", 400)
        title = data.get("title")
        if not isinstance(title, str) or not title.strip():
            return _error("title is required and must be a non-empty string", 400)
        description = data.get("description", "")
        if not isinstance(description, str):
            return _error("description must be a string", 400)
        goal = data.get("goal")
        if not _valid_amount(goal):
            return _error("goal is required and must be a number greater than 0", 400)
        deadline = _parse_deadline(data.get("deadline"))
        if deadline is None:
            return _error(
                "deadline is required and must be an ISO 8601 datetime string", 400
            )
        if deadline <= datetime.now(timezone.utc):
            return _error("deadline must be in the future", 400)
        campaign_id = app.config["NEXT_CAMPAIGN_ID"]
        app.config["NEXT_CAMPAIGN_ID"] += 1
        campaign = {
            "id": campaign_id,
            "title": title.strip(),
            "description": description,
            "goal": goal,
            "deadline": data["deadline"],
            "raised": 0,
            "status": "active",
            "pledges": [],
        }
        app.config["CAMPAIGNS"][campaign_id] = campaign
        return jsonify(_serialize(campaign)), 201

    @app.get("/campaigns")
    def list_campaigns():
        campaigns = sorted(
            app.config["CAMPAIGNS"].values(), key=lambda c: c["id"]
        )
        status = request.args.get("status")
        if status is not None:
            if status not in STATUSES:
                return _error(f"status must be one of {', '.join(STATUSES)}", 400)
            campaigns = [
                c for c in campaigns if _effective_status(c) == status
            ]
        return jsonify([_serialize(c) for c in campaigns])

    @app.get("/campaigns/<int:campaign_id>")
    def get_campaign(campaign_id):
        campaign, err = _get_campaign(campaign_id)
        if err is not None:
            return err
        return jsonify(_serialize(campaign))

    @app.post("/campaigns/<int:campaign_id>/pledges")
    def create_pledge(campaign_id):
        campaign, err = _get_campaign(campaign_id)
        if err is not None:
            return err
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("request body must be a JSON object", 400)
        backer = data.get("backer")
        if not isinstance(backer, str) or not backer.strip():
            return _error("backer is required and must be a non-empty string", 400)
        amount = data.get("amount")
        if not _valid_amount(amount):
            return _error(
                "amount is required and must be a number greater than 0", 400
            )
        if campaign["status"] == "funded":
            return _error("campaign is already funded", 409)
        if _is_expired(campaign):
            campaign["status"] = "expired"
            return _error("campaign deadline has passed", 409)
        remaining = campaign["goal"] - campaign["raised"]
        if amount > remaining:
            return _error(
                f"pledge exceeds remaining amount; {remaining:g} remaining", 400
            )
        pledge_id = app.config["NEXT_PLEDGE_ID"]
        app.config["NEXT_PLEDGE_ID"] += 1
        pledge = {
            "id": pledge_id,
            "backer": backer.strip(),
            "amount": amount,
            "pledged_at": datetime.now(timezone.utc).isoformat(),
        }
        campaign["pledges"].append(pledge)
        campaign["raised"] += amount
        if campaign["raised"] >= campaign["goal"]:
            # Clamp: a pledge can never exceed the remaining amount, so
            # reaching (or, with float rounding, nudging past) the goal
            # means exactly funded, never over-funded.
            campaign["raised"] = campaign["goal"]
            campaign["status"] = "funded"
        return jsonify(pledge), 201

    @app.get("/campaigns/<int:campaign_id>/pledges")
    def list_pledges(campaign_id):
        campaign, err = _get_campaign(campaign_id)
        if err is not None:
            return err
        # Newest first (highest pledge id first).
        pledges = sorted(campaign["pledges"], key=lambda p: p["id"], reverse=True)
        return jsonify(pledges)

    @app.errorhandler(404)
    def handle_404(exc):
        return _error("route not found", 404)

    return app
