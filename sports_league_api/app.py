"""REST sports-league API built with Flask.

In-memory store, fresh for each app instance (nothing is written to
disk). All responses are JSON. Endpoints:

- ``POST /teams`` — create a team (``{"name": str}``)
- ``GET /teams`` — list all teams
- ``GET /teams/<id>`` — fetch one team
- ``POST /fixtures`` — create a fixture
  (``{"home_team_id": int, "away_team_id": int, "date": "YYYY-MM-DD"?}``)
- ``GET /fixtures`` — list all fixtures
- ``GET /fixtures/<id>`` — fetch one fixture
- ``POST /fixtures/<id>/result`` — record a result
  (``{"home_score": int, "away_score": int, "scorers": [... ]?}``)
- ``GET /table`` — league table, sorted by points, goal difference,
  goals for, then name
- ``GET /top-scorers`` — players sorted by goals desc, then name asc

Points: win 3, draw 1, loss 0. A fixture starts ``scheduled`` and
becomes ``played`` once its result is recorded (exactly once).
"""
from datetime import datetime

from flask import Flask, jsonify, request


def create_app():
    """Return a Flask app with a fresh, empty in-memory league store."""
    app = Flask(__name__)
    app.config["TEAMS"] = {}
    app.config["NEXT_TEAM_ID"] = 1
    app.config["FIXTURES"] = {}
    app.config["NEXT_FIXTURE_ID"] = 1
    # player name -> {"player": str, "team_id": int, "goals": int}
    app.config["SCORERS"] = {}

    def _error(message, status):
        return jsonify({"error": message}), status

    def _is_int(value):
        # bool is a subclass of int; reject it explicitly.
        return isinstance(value, int) and not isinstance(value, bool)

    def _get_team(team_id):
        if not _is_int(team_id):
            return None, _error("team id must be an integer", 400)
        team = app.config["TEAMS"].get(team_id)
        if team is None:
            return None, _error(f"team {team_id} not found", 404)
        return team, None

    def _public_fixture(fixture):
        teams = app.config["TEAMS"]
        return {
            "id": fixture["id"],
            "home_team_id": fixture["home_team_id"],
            "away_team_id": fixture["away_team_id"],
            "home_team": teams[fixture["home_team_id"]]["name"],
            "away_team": teams[fixture["away_team_id"]]["name"],
            "date": fixture["date"],
            "status": fixture["status"],
            "home_score": fixture["home_score"],
            "away_score": fixture["away_score"],
            "scorers": fixture["scorers"],
        }

    @app.post("/teams")
    def create_team():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("request body must be a JSON object", 400)
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            return _error("name is required and must be a non-empty string", 400)
        name = name.strip()
        for team in app.config["TEAMS"].values():
            if team["name"].lower() == name.lower():
                return _error(f"team '{name}' already exists", 409)
        team_id = app.config["NEXT_TEAM_ID"]
        app.config["NEXT_TEAM_ID"] += 1
        team = {"id": team_id, "name": name}
        app.config["TEAMS"][team_id] = team
        return jsonify(team), 201

    @app.get("/teams")
    def list_teams():
        teams = sorted(app.config["TEAMS"].values(), key=lambda t: t["id"])
        return jsonify(teams)

    @app.get("/teams/<int:team_id>")
    def get_team(team_id):
        team, err = _get_team(team_id)
        if err is not None:
            return err
        return jsonify(team)

    @app.post("/fixtures")
    def create_fixture():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("request body must be a JSON object", 400)
        home_id = data.get("home_team_id")
        away_id = data.get("away_team_id")
        if not _is_int(home_id) or not _is_int(away_id):
            return _error(
                "home_team_id and away_team_id are required and must be integers",
                400,
            )
        if home_id == away_id:
            return _error("home_team_id and away_team_id must be different", 400)
        for team_id in (home_id, away_id):
            _team, err = _get_team(team_id)
            if err is not None:
                return err
        date = data.get("date")
        if date is not None:
            if not isinstance(date, str):
                return _error("date must be a string in YYYY-MM-DD format", 400)
            try:
                datetime.strptime(date, "%Y-%m-%d")
            except ValueError:
                return _error("date must be a valid date in YYYY-MM-DD format", 400)
        fixture_id = app.config["NEXT_FIXTURE_ID"]
        app.config["NEXT_FIXTURE_ID"] += 1
        fixture = {
            "id": fixture_id,
            "home_team_id": home_id,
            "away_team_id": away_id,
            "date": date,
            "status": "scheduled",
            "home_score": None,
            "away_score": None,
            "scorers": [],
        }
        app.config["FIXTURES"][fixture_id] = fixture
        return jsonify(_public_fixture(fixture)), 201

    @app.get("/fixtures")
    def list_fixtures():
        fixtures = sorted(
            app.config["FIXTURES"].values(), key=lambda f: f["id"]
        )
        return jsonify([_public_fixture(f) for f in fixtures])

    @app.get("/fixtures/<int:fixture_id>")
    def get_fixture(fixture_id):
        fixture = app.config["FIXTURES"].get(fixture_id)
        if fixture is None:
            return _error(f"fixture {fixture_id} not found", 404)
        return jsonify(_public_fixture(fixture))

    @app.post("/fixtures/<int:fixture_id>/result")
    def record_result(fixture_id):
        fixture = app.config["FIXTURES"].get(fixture_id)
        if fixture is None:
            return _error(f"fixture {fixture_id} not found", 404)
        if fixture["status"] == "played":
            return _error(
                f"fixture {fixture_id} already has a result recorded", 409
            )
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("request body must be a JSON object", 400)
        home_score = data.get("home_score")
        away_score = data.get("away_score")
        if not _is_int(home_score) or not _is_int(away_score):
            return _error(
                "home_score and away_score are required and must be integers",
                400,
            )
        if home_score < 0 or away_score < 0:
            return _error("home_score and away_score must be non-negative", 400)
        scorers = data.get("scorers", [])
        if not isinstance(scorers, list):
            return _error("scorers must be a list", 400)
        goals_by_team = {fixture["home_team_id"]: 0, fixture["away_team_id"]: 0}
        clean_scorers = []
        for scorer in scorers:
            if not isinstance(scorer, dict):
                return _error("each scorer must be an object", 400)
            player = scorer.get("player")
            team_id = scorer.get("team_id")
            goals = scorer.get("goals")
            if not isinstance(player, str) or not player.strip():
                return _error("each scorer needs a non-empty player name", 400)
            if not _is_int(team_id) or team_id not in goals_by_team:
                return _error(
                    "each scorer's team_id must be one of the fixture's teams",
                    400,
                )
            if not _is_int(goals) or goals < 1:
                return _error("each scorer's goals must be a positive integer", 400)
            goals_by_team[team_id] += goals
            clean_scorers.append(
                {"player": player.strip(), "team_id": team_id, "goals": goals}
            )
        if goals_by_team[fixture["home_team_id"]] > home_score:
            return _error(
                "home scorers' goals exceed the home_score", 400
            )
        if goals_by_team[fixture["away_team_id"]] > away_score:
            return _error(
                "away scorers' goals exceed the away_score", 400
            )
        fixture["status"] = "played"
        fixture["home_score"] = home_score
        fixture["away_score"] = away_score
        fixture["scorers"] = clean_scorers
        for scorer in clean_scorers:
            entry = app.config["SCORERS"].get(scorer["player"])
            if entry is None:
                app.config["SCORERS"][scorer["player"]] = {
                    "player": scorer["player"],
                    "team_id": scorer["team_id"],
                    "goals": scorer["goals"],
                }
            else:
                entry["goals"] += scorer["goals"]
        return jsonify(_public_fixture(fixture))

    @app.get("/table")
    def league_table():
        teams = app.config["TEAMS"]
        rows = {}
        for team_id, team in teams.items():
            rows[team_id] = {
                "team_id": team_id,
                "team": team["name"],
                "played": 0,
                "won": 0,
                "drawn": 0,
                "lost": 0,
                "goals_for": 0,
                "goals_against": 0,
                "goal_difference": 0,
                "points": 0,
                "form": "",
            }
        form_history = {team_id: [] for team_id in teams}
        for fixture in sorted(
            app.config["FIXTURES"].values(), key=lambda f: f["id"]
        ):
            if fixture["status"] != "played":
                continue
            home = rows[fixture["home_team_id"]]
            away = rows[fixture["away_team_id"]]
            home["played"] += 1
            away["played"] += 1
            home["goals_for"] += fixture["home_score"]
            home["goals_against"] += fixture["away_score"]
            away["goals_for"] += fixture["away_score"]
            away["goals_against"] += fixture["home_score"]
            if fixture["home_score"] > fixture["away_score"]:
                home["won"] += 1
                home["points"] += 3
                away["lost"] += 1
                form_history[fixture["home_team_id"]].append("W")
                form_history[fixture["away_team_id"]].append("L")
            elif fixture["home_score"] < fixture["away_score"]:
                away["won"] += 1
                away["points"] += 3
                home["lost"] += 1
                form_history[fixture["home_team_id"]].append("L")
                form_history[fixture["away_team_id"]].append("W")
            else:
                home["drawn"] += 1
                away["drawn"] += 1
                home["points"] += 1
                away["points"] += 1
                form_history[fixture["home_team_id"]].append("D")
                form_history[fixture["away_team_id"]].append("D")
        table = []
        for team_id, row in rows.items():
            row["goal_difference"] = row["goals_for"] - row["goals_against"]
            row["form"] = "".join(form_history[team_id][-5:])
            table.append(row)
        table.sort(
            key=lambda r: (
                -r["points"],
                -r["goal_difference"],
                -r["goals_for"],
                r["team"].lower(),
            )
        )
        return jsonify(table)

    @app.get("/top-scorers")
    def top_scorers():
        teams = app.config["TEAMS"]
        scorers = []
        for entry in app.config["SCORERS"].values():
            scorers.append(
                {
                    "player": entry["player"],
                    "team_id": entry["team_id"],
                    "team": teams[entry["team_id"]]["name"],
                    "goals": entry["goals"],
                }
            )
        scorers.sort(key=lambda s: (-s["goals"], s["player"].lower()))
        return jsonify(scorers)

    @app.errorhandler(404)
    def handle_404(exc):
        return _error("route not found", 404)

    return app
