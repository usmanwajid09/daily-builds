"""Podcast subscriptions API built with Flask.

In-memory store, fresh for each app instance (nothing is written to
disk). All responses are JSON. Endpoints:

- ``POST /shows`` — add a show (``{"title": str, "host": str}``)
- ``GET /shows`` — list shows with episode counts, played counts,
  progress % and subscription state
- ``GET /shows/<id>`` — one show with its episodes
- ``POST /shows/<id>/episodes`` — add an episode
  (``{"title": str, "duration_min": number}``)
- ``POST /shows/<id>/subscribe`` — subscribe to a show
- ``POST /shows/<id>/unsubscribe`` — unsubscribe from a show
- ``POST /episodes/<id>/played`` — mark an episode as played
- ``GET /queue`` — unplayed episodes of subscribed shows, in order
"""


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def create_app():
    """Return a Flask app with a fresh, empty in-memory podcast store."""
    from flask import Flask, jsonify, request

    app = Flask(__name__)
    app.config["SHOWS"] = {}  # id -> {"id", "title", "host", "subscribed"}
    app.config["EPISODES"] = {}  # id -> {"id", "show_id", "title", "duration_min", "played"}
    app.config["NEXT_SHOW_ID"] = 1
    app.config["NEXT_EPISODE_ID"] = 1

    def _error(message, status):
        return jsonify({"error": message}), status

    def _show_view(show):
        episodes = [e for e in app.config["EPISODES"].values() if e["show_id"] == show["id"]]
        played = sum(1 for e in episodes if e["played"])
        total = len(episodes)
        return {
            "id": show["id"],
            "title": show["title"],
            "host": show["host"],
            "subscribed": show["subscribed"],
            "episode_count": total,
            "played_count": played,
            "progress_pct": round(played / total * 100, 1) if total else 0.0,
        }

    @app.post("/shows")
    def create_show():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("Request body must be a JSON object", 400)
        title = data.get("title")
        host = data.get("host")
        if not isinstance(title, str) or not title.strip():
            return _error("title is required and must be a non-empty string", 400)
        if not isinstance(host, str) or not host.strip():
            return _error("host is required and must be a non-empty string", 400)
        show_id = app.config["NEXT_SHOW_ID"]
        app.config["NEXT_SHOW_ID"] += 1
        show = {"id": show_id, "title": title.strip(), "host": host.strip(), "subscribed": False}
        app.config["SHOWS"][show_id] = show
        return jsonify(_show_view(show)), 201

    @app.get("/shows")
    def list_shows():
        return jsonify([_show_view(s) for s in app.config["SHOWS"].values()])

    @app.get("/shows/<int:show_id>")
    def get_show(show_id):
        show = app.config["SHOWS"].get(show_id)
        if show is None:
            return _error(f"show {show_id} not found", 404)
        view = _show_view(show)
        view["episodes"] = [
            e for e in app.config["EPISODES"].values() if e["show_id"] == show_id
        ]
        return jsonify(view)

    @app.post("/shows/<int:show_id>/episodes")
    def add_episode(show_id):
        show = app.config["SHOWS"].get(show_id)
        if show is None:
            return _error(f"show {show_id} not found", 404)
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("Request body must be a JSON object", 400)
        title = data.get("title")
        duration = data.get("duration_min")
        if not isinstance(title, str) or not title.strip():
            return _error("title is required and must be a non-empty string", 400)
        if not _is_number(duration) or duration <= 0:
            return _error("duration_min is required and must be a positive number", 400)
        episode_id = app.config["NEXT_EPISODE_ID"]
        app.config["NEXT_EPISODE_ID"] += 1
        episode = {
            "id": episode_id,
            "show_id": show_id,
            "title": title.strip(),
            "duration_min": duration,
            "played": False,
        }
        app.config["EPISODES"][episode_id] = episode
        return jsonify(episode), 201

    def _set_subscription(show_id, subscribe):
        show = app.config["SHOWS"].get(show_id)
        if show is None:
            return _error(f"show {show_id} not found", 404)
        if subscribe and show["subscribed"]:
            return _error(f"already subscribed to show {show_id}", 409)
        if not subscribe and not show["subscribed"]:
            return _error(f"not subscribed to show {show_id}", 409)
        show["subscribed"] = subscribe
        return jsonify(_show_view(show))

    @app.post("/shows/<int:show_id>/subscribe")
    def subscribe(show_id):
        return _set_subscription(show_id, True)

    @app.post("/shows/<int:show_id>/unsubscribe")
    def unsubscribe(show_id):
        return _set_subscription(show_id, False)

    @app.post("/episodes/<int:episode_id>/played")
    def mark_played(episode_id):
        episode = app.config["EPISODES"].get(episode_id)
        if episode is None:
            return _error(f"episode {episode_id} not found", 404)
        if episode["played"]:
            return _error(f"episode {episode_id} is already marked as played", 409)
        episode["played"] = True
        return jsonify(episode)

    @app.get("/queue")
    def queue():
        subscribed_ids = {s["id"] for s in app.config["SHOWS"].values() if s["subscribed"]}
        pending = [
            e for e in app.config["EPISODES"].values()
            if e["show_id"] in subscribed_ids and not e["played"]
        ]
        pending.sort(key=lambda e: (app.config["SHOWS"][e["show_id"]]["title"], e["id"]))
        return jsonify([
            {
                "episode_id": e["id"],
                "title": e["title"],
                "duration_min": e["duration_min"],
                "show_id": e["show_id"],
                "show_title": app.config["SHOWS"][e["show_id"]]["title"],
            }
            for e in pending
        ])

    return app
