"""Demo: build a small league, record results, print the table.

Runs entirely through Flask's test client — no server is started.
Works from any directory thanks to the sys.path bootstrap below.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sports_league_api.app import create_app  # noqa: E402


def main():
    client = create_app().test_client()

    teams = {}
    for name in ("Arsenal", "Chelsea", "Liverpool", "Spurs"):
        team = client.post("/teams", json={"name": name}).get_json()
        teams[name] = team["id"]
        print(f"Created team: {team}")

    def fixture(home, away, date):
        resp = client.post(
            "/fixtures",
            json={
                "home_team_id": teams[home],
                "away_team_id": teams[away],
                "date": date,
            },
        )
        return resp.get_json()

    def result(fixture_id, home_score, away_score, scorers=None):
        payload = {"home_score": home_score, "away_score": away_score}
        if scorers:
            payload["scorers"] = scorers
        resp = client.post(f"/fixtures/{fixture_id}/result", json=payload)
        return resp.get_json()

    f1 = fixture("Arsenal", "Chelsea", "2026-12-05")
    f2 = fixture("Liverpool", "Spurs", "2026-12-05")
    f3 = fixture("Chelsea", "Liverpool", "2026-12-06")
    f4 = fixture("Spurs", "Arsenal", "2026-12-06")
    print(f"Created 4 fixtures (ids {f1['id']}, {f2['id']}, {f3['id']}, {f4['id']})")

    print(result(f1["id"], 3, 1, scorers=[
        {"player": "Saka", "team_id": teams["Arsenal"], "goals": 2},
        {"player": "Odegaard", "team_id": teams["Arsenal"], "goals": 1},
        {"player": "Palmer", "team_id": teams["Chelsea"], "goals": 1},
    ]))
    print(result(f2["id"], 2, 2, scorers=[
        {"player": "Salah", "team_id": teams["Liverpool"], "goals": 2},
        {"player": "Son", "team_id": teams["Spurs"], "goals": 1},
        {"player": "Maddison", "team_id": teams["Spurs"], "goals": 1},
    ]))
    print(result(f3["id"], 0, 2, scorers=[
        {"player": "Salah", "team_id": teams["Liverpool"], "goals": 1},
        {"player": "Gakpo", "team_id": teams["Liverpool"], "goals": 1},
    ]))
    print(result(f4["id"], 1, 1, scorers=[
        {"player": "Son", "team_id": teams["Spurs"], "goals": 1},
        {"player": "Saka", "team_id": teams["Arsenal"], "goals": 1},
    ]))

    table = client.get("/table").get_json()
    print("\nLeague table:")
    for row in table:
        print(
            f"  {row['team']}: {row['points']} pts, "
            f"GD {row['goal_difference']:+d}, GF {row['goals_for']}, "
            f"P {row['played']} W{row['won']} D{row['drawn']} L{row['lost']}, "
            f"form {row['form'] or '-'}"
        )
    leader = table[0]
    print(
        f"\nLeader: {leader['team']} with {leader['points']} points "
        f"(GD {leader['goal_difference']:+d}, form {leader['form']})"
    )

    scorers = client.get("/top-scorers").get_json()
    print("\nTop scorers:")
    for scorer in scorers:
        print(f"  {scorer['player']} ({scorer['team']}): {scorer['goals']} goals")
    top = scorers[0]
    print(f"\nTop scorer: {top['player']} with {top['goals']} goals")


if __name__ == "__main__":
    main()
