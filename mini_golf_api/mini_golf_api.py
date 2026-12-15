"""Mini golf API: courses with per-hole pars, rounds, scores, leaderboard."""
from flask import Flask, jsonify, request


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def create_app():
    app = Flask(__name__)
    courses, rounds = {}, {}
    counters = {"course": 0, "round": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    def round_view(r):
        course = courses[r["course_id"]]
        played_par = sum(course["pars"][h - 1] for h in r["scores"])
        total = sum(r["scores"].values())
        return {**r, "scores": {str(h): s for h, s in sorted(r["scores"].items())},
                "holes_played": len(r["scores"]), "total": total,
                "course_par": course["total_par"], "vs_par": total - played_par,
                "status": "complete" if len(r["scores"]) == len(course["pars"]) else "in_progress"}

    @app.post("/courses")
    def create_course():
        data = request.get_json(silent=True) or {}
        name, pars = data.get("name"), data.get("pars")
        if not isinstance(name, str) or not name.strip():
            return err("name is required", 400)
        if (not isinstance(pars, list) or not 1 <= len(pars) <= 18
                or any(not _is_int(p) or not 2 <= p <= 5 for p in pars)):
            return err("pars must be a list of 1-18 integers, each 2-5", 400)
        if any(c["name"].lower() == name.strip().lower() for c in courses.values()):
            return err("course name already exists", 409)
        counters["course"] += 1
        course = {"id": counters["course"], "name": name.strip(), "pars": pars,
                  "holes": len(pars), "total_par": sum(pars)}
        courses[course["id"]] = course
        return jsonify(course), 201

    @app.get("/courses")
    def list_courses():
        return jsonify({"courses": list(courses.values())})

    @app.get("/courses/<int:course_id>")
    def get_course(course_id):
        course = courses.get(course_id)
        if not course:
            return err("course not found", 404)
        return jsonify(course)

    @app.post("/rounds")
    def create_round():
        data = request.get_json(silent=True) or {}
        course_id, player = data.get("course_id"), data.get("player")
        if not _is_int(course_id):
            return err("course_id must be an integer", 400)
        if course_id not in courses:
            return err("course not found", 404)
        if not isinstance(player, str) or not player.strip():
            return err("player is required", 400)
        counters["round"] += 1
        rnd = {"id": counters["round"], "course_id": course_id,
               "player": player.strip(), "scores": {}}
        rounds[rnd["id"]] = rnd
        return jsonify(round_view(rnd)), 201

    @app.get("/rounds/<int:round_id>")
    def get_round(round_id):
        rnd = rounds.get(round_id)
        if not rnd:
            return err("round not found", 404)
        return jsonify(round_view(rnd))

    @app.post("/rounds/<int:round_id>/scores")
    def add_score(round_id):
        rnd = rounds.get(round_id)
        if not rnd:
            return err("round not found", 404)
        data = request.get_json(silent=True) or {}
        hole, strokes = data.get("hole"), data.get("strokes")
        course = courses[rnd["course_id"]]
        if not _is_int(hole) or not 1 <= hole <= len(course["pars"]):
            return err(f"hole must be 1-{len(course['pars'])}", 400)
        if not _is_int(strokes) or not 1 <= strokes <= 10:
            return err("strokes must be 1-10", 400)
        if hole in rnd["scores"]:
            return err("score already recorded for that hole", 409)
        rnd["scores"][hole] = strokes
        view = round_view(rnd)
        view["hole_par"] = course["pars"][hole - 1]
        view["hole_result"] = {0: "par", -1: "birdie", -2: "eagle"}.get(
            strokes - course["pars"][hole - 1],
            "bogey" if strokes > course["pars"][hole - 1] else "under par")
        return jsonify(view), 201

    @app.get("/leaderboard")
    def leaderboard():
        course_id = request.args.get("course_id", type=int)
        if course_id is not None and course_id not in courses:
            return err("course not found", 404)
        views = [round_view(r) for r in rounds.values()
                 if (course_id is None or r["course_id"] == course_id)]
        complete = sorted((v for v in views if v["status"] == "complete"),
                          key=lambda v: v["total"])
        return jsonify({"leaderboard": [
            {"player": v["player"], "course_id": v["course_id"], "total": v["total"],
             "course_par": v["course_par"], "vs_par": v["vs_par"]} for v in complete]})

    return app


if __name__ == "__main__":
    create_app().run(debug=True)
