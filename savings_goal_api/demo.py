"""Demo for savings_goal_api: creates goals, deposits, withdraws,
and prints progress and the summary. Run from the repo root:

    python savings_goal_api/demo.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from savings_goal_api.app import create_app


def main():
    app = create_app()
    app.config["TESTING"] = True
    client = app.test_client()

    goals = [
        {"name": "New laptop", "target": 150000, "deadline": "2027-06-30"},
        {"name": "Emergency fund", "target": 50000, "deadline": "2027-03-31"},
        {"name": "Japan trip", "target": 300000, "deadline": "2027-12-31"},
    ]
    created = [client.post("/goals", json=g).get_json() for g in goals]
    print(f"Created {len(created)} goals:")
    for g in created:
        print(f"  - {g['name']}: target {g['target']}, deadline {g['deadline']}")

    client.post(f"/goals/{created[0]['id']}/deposit", json={"amount": 60000})
    client.post(f"/goals/{created[1]['id']}/deposit", json={"amount": 50000})
    client.post(f"/goals/{created[2]['id']}/deposit", json={"amount": 45000})
    client.post(f"/goals/{created[2]['id']}/withdraw", json={"amount": 5000})
    print("Deposited 60000 to New laptop, 50000 to Emergency fund,")
    print("45000 to Japan trip, then withdrew 5000 from Japan trip.")

    print("\nGoals sorted by deadline:")
    for g in client.get("/goals").get_json():
        print(
            f"  - {g['name']}: saved {g['saved']}/{g['target']} "
            f"({g['progress_pct']}%), remaining {g['remaining']}, "
            f"on_track={g['on_track']}, complete={g['complete']}"
        )

    summary = client.get("/goals/summary").get_json()
    print(
        f"\nSummary: {summary['total_goals']} goals, "
        f"total saved {summary['total_saved']} of {summary['total_target']} "
        f"({summary['overall_progress_pct']}%), "
        f"{summary['goals_on_track']} on track, {summary['goals_complete']} complete."
    )


if __name__ == "__main__":
    main()
