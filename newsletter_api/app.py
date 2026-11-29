"""Flask newsletter API.

In-memory store, fresh for each app instance (nothing is written to
disk). All responses are JSON. Endpoints:

- ``POST /subscribers`` — subscribe (``{"email": str, "name": str?}``).
  The email must look like an address; subscribing an address that is
  already subscribed returns 409.
- ``GET /subscribers`` — list subscribers; ``?status=subscribed|unsubscribed``
- ``GET /subscribers/<id>`` — fetch one subscriber
- ``POST /subscribers/<id>/unsubscribe`` — unsubscribe (409 if already
  unsubscribed)
- ``POST /subscribers/<id>/resubscribe`` — subscribe again (409 if
  already subscribed)
- ``DELETE /subscribers/<id>`` — delete a subscriber
- ``POST /campaigns`` — create a campaign (``{"subject": str,
  "body": str}``)
- ``GET /campaigns`` — list campaigns
- ``GET /campaigns/<id>`` — fetch one campaign
- ``POST /campaigns/<id>/send`` — "send" to every subscribed
  subscriber (simulated; 409 if already sent)
- ``POST /campaigns/<id>/open`` — record an open
  (``{"subscriber_id": int}``; 409 if that subscriber already opened it)
- ``GET /campaigns/<id>/stats`` — sent count, opens, open rate
- ``GET /stats`` — subscriber and campaign counts

A subscriber is ``{"id": int, "email": str, "name": str,
"status": "subscribed" | "unsubscribed"}``. A campaign is
``{"id": int, "subject": str, "body": str, "sent": bool,
"sent_count": int, "opens": int, "open_rate": float}``.
"""
import re

from flask import Flask, jsonify, request

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def create_app():
    """Return a Flask app with a fresh, empty in-memory newsletter store."""
    app = Flask(__name__)
    state = {"subscribers": {}, "campaigns": {}, "next_sub": 1, "next_camp": 1}

    def error(message, code):
        return jsonify({"error": message}), code

    def _open_rate(campaign):
        if not campaign["sent_count"]:
            return 0.0
        return round(campaign["opens"] / campaign["sent_count"], 3)

    def _campaign_public(campaign):
        return {
            "id": campaign["id"],
            "subject": campaign["subject"],
            "body": campaign["body"],
            "sent": campaign["sent"],
            "sent_count": campaign["sent_count"],
            "opens": campaign["opens"],
            "open_rate": _open_rate(campaign),
        }

    @app.route("/subscribers", methods=["POST"])
    def subscribe():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return error("JSON body required", 400)
        email = data.get("email")
        if not isinstance(email, str) or not EMAIL_RE.match(email.strip()):
            return error("email must be a valid email address", 400)
        email = email.strip().lower()
        name = data.get("name", "")
        if name is not None and not isinstance(name, str):
            return error("name must be a string", 400)
        for sub in state["subscribers"].values():
            if sub["email"] == email and sub["status"] == "subscribed":
                return error(f"email {email} is already subscribed", 409)
            if sub["email"] == email and sub["status"] == "unsubscribed":
                sub["status"] = "subscribed"
                sub["name"] = name or sub["name"]
                return jsonify(sub), 200
        sub = {
            "id": state["next_sub"],
            "email": email,
            "name": name or "",
            "status": "subscribed",
        }
        state["subscribers"][sub["id"]] = sub
        state["next_sub"] += 1
        return jsonify(sub), 201

    @app.route("/subscribers", methods=["GET"])
    def list_subscribers():
        status = request.args.get("status")
        subs = list(state["subscribers"].values())
        if status:
            if status not in ("subscribed", "unsubscribed"):
                return error("status must be 'subscribed' or 'unsubscribed'", 400)
            subs = [s for s in subs if s["status"] == status]
        return jsonify(subs)

    @app.route("/subscribers/<int:sub_id>", methods=["GET"])
    def get_subscriber(sub_id):
        sub = state["subscribers"].get(sub_id)
        if sub is None:
            return error(f"subscriber {sub_id} not found", 404)
        return jsonify(sub)

    @app.route("/subscribers/<int:sub_id>/unsubscribe", methods=["POST"])
    def unsubscribe(sub_id):
        sub = state["subscribers"].get(sub_id)
        if sub is None:
            return error(f"subscriber {sub_id} not found", 404)
        if sub["status"] == "unsubscribed":
            return error(f"subscriber {sub_id} is already unsubscribed", 409)
        sub["status"] = "unsubscribed"
        return jsonify(sub)

    @app.route("/subscribers/<int:sub_id>/resubscribe", methods=["POST"])
    def resubscribe(sub_id):
        sub = state["subscribers"].get(sub_id)
        if sub is None:
            return error(f"subscriber {sub_id} not found", 404)
        if sub["status"] == "subscribed":
            return error(f"subscriber {sub_id} is already subscribed", 409)
        sub["status"] = "subscribed"
        return jsonify(sub)

    @app.route("/subscribers/<int:sub_id>", methods=["DELETE"])
    def delete_subscriber(sub_id):
        if sub_id not in state["subscribers"]:
            return error(f"subscriber {sub_id} not found", 404)
        del state["subscribers"][sub_id]
        return jsonify({"deleted": sub_id})

    @app.route("/campaigns", methods=["POST"])
    def create_campaign():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return error("JSON body required", 400)
        subject = data.get("subject")
        body = data.get("body")
        if not isinstance(subject, str) or not subject.strip():
            return error("subject is required and must be a non-empty string", 400)
        if not isinstance(body, str) or not body.strip():
            return error("body is required and must be a non-empty string", 400)
        campaign = {
            "id": state["next_camp"],
            "subject": subject.strip(),
            "body": body.strip(),
            "sent": False,
            "sent_count": 0,
            "opens": 0,
            "opened_by": [],
        }
        state["campaigns"][campaign["id"]] = campaign
        state["next_camp"] += 1
        return jsonify(_campaign_public(campaign)), 201

    @app.route("/campaigns", methods=["GET"])
    def list_campaigns():
        return jsonify([_campaign_public(c) for c in state["campaigns"].values()])

    @app.route("/campaigns/<int:camp_id>", methods=["GET"])
    def get_campaign(camp_id):
        campaign = state["campaigns"].get(camp_id)
        if campaign is None:
            return error(f"campaign {camp_id} not found", 404)
        return jsonify(_campaign_public(campaign))

    @app.route("/campaigns/<int:camp_id>/send", methods=["POST"])
    def send_campaign(camp_id):
        campaign = state["campaigns"].get(camp_id)
        if campaign is None:
            return error(f"campaign {camp_id} not found", 404)
        if campaign["sent"]:
            return error(f"campaign {camp_id} has already been sent", 409)
        recipients = [s for s in state["subscribers"].values()
                      if s["status"] == "subscribed"]
        campaign["sent"] = True
        campaign["sent_count"] = len(recipients)
        return jsonify(_campaign_public(campaign))

    @app.route("/campaigns/<int:camp_id>/open", methods=["POST"])
    def record_open(camp_id):
        campaign = state["campaigns"].get(camp_id)
        if campaign is None:
            return error(f"campaign {camp_id} not found", 404)
        if not campaign["sent"]:
            return error(f"campaign {camp_id} has not been sent yet", 400)
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return error("JSON body required", 400)
        sub_id = data.get("subscriber_id")
        if not isinstance(sub_id, int) or isinstance(sub_id, bool):
            return error("subscriber_id is required and must be an integer", 400)
        if sub_id not in state["subscribers"]:
            return error(f"subscriber {sub_id} not found", 404)
        if sub_id in campaign["opened_by"]:
            return error(f"subscriber {sub_id} has already opened campaign {camp_id}", 409)
        campaign["opened_by"].append(sub_id)
        campaign["opens"] = len(campaign["opened_by"])
        return jsonify(_campaign_public(campaign))

    @app.route("/campaigns/<int:camp_id>/stats", methods=["GET"])
    def campaign_stats(camp_id):
        campaign = state["campaigns"].get(camp_id)
        if campaign is None:
            return error(f"campaign {camp_id} not found", 404)
        return jsonify({
            "campaign_id": campaign["id"],
            "subject": campaign["subject"],
            "sent": campaign["sent"],
            "sent_count": campaign["sent_count"],
            "opens": campaign["opens"],
            "open_rate": _open_rate(campaign),
        })

    @app.route("/stats", methods=["GET"])
    def stats():
        subs = list(state["subscribers"].values())
        camps = list(state["campaigns"].values())
        return jsonify({
            "total_subscribers": len(subs),
            "subscribed": sum(1 for s in subs if s["status"] == "subscribed"),
            "unsubscribed": sum(1 for s in subs if s["status"] == "unsubscribed"),
            "total_campaigns": len(camps),
            "sent_campaigns": sum(1 for c in camps if c["sent"]),
        })

    return app
