"""Demo: run a ranked-choice election via Flask's test client.

Runs standalone from any directory. Two elections are tallied:

1. Club President — no first-round majority, so the lowest candidate
   is eliminated and second preferences decide the winner (2 rounds).
2. Snack Vote — a clear first-round majority (1 round).
"""
import os
import sys

# Make the repo root importable no matter where this file is run from.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from election_api.app import create_app


def _setup_election(client, title, names):
    election = client.post(
        "/elections", json={"title": title}
    ).get_json()
    candidates = [
        client.post(
            f"/elections/{election['id']}/candidates", json={"name": name}
        ).get_json()
        for name in names
    ]
    return election["id"], {c["name"]: c["id"] for c in candidates}


def main():
    client = create_app().test_client()

    # Election 1: 9 ballots, no first-round majority.
    eid, ids = _setup_election(
        client, "Club President", ["Ayesha", "Bilal", "Chen"]
    )
    ballots = [
        ("v1", ["Ayesha", "Bilal", "Chen"]),
        ("v2", ["Ayesha", "Bilal", "Chen"]),
        ("v3", ["Ayesha", "Chen", "Bilal"]),
        ("v4", ["Ayesha", "Chen", "Bilal"]),
        ("v5", ["Bilal", "Ayesha", "Chen"]),
        ("v6", ["Bilal", "Chen", "Ayesha"]),
        ("v7", ["Bilal", "Chen", "Ayesha"]),
        ("v8", ["Chen", "Bilal", "Ayesha"]),
        ("v9", ["Chen", "Ayesha", "Bilal"]),
    ]
    for voter_id, names in ballots:
        resp = client.post(
            f"/elections/{eid}/votes",
            json={"voter_id": voter_id, "ranking": [ids[n] for n in names]},
        )
        assert resp.status_code == 201, resp.get_json()
    results = client.get(f"/elections/{eid}/results").get_json()
    print(f"Election 1 (Club President): {results['total_ballots']} ballots")
    for rnd in results["rounds"]:
        counts = ", ".join(
            f"{c['name']}={c['votes']}" for c in rnd["counts"]
        )
        elim = rnd["eliminated"]
        elim_text = f", eliminated {elim['name']}" if elim else ""
        print(f"  Round {rnd['round']}: {counts}{elim_text}")
    print(f"  Winner: {results['winner']['name']} "
          f"after {len(results['rounds'])} rounds")

    # Election 2: 5 ballots, first-round majority for Mango.
    eid2, ids2 = _setup_election(client, "Snack Vote", ["Mango", "Apple"])
    for i, choice in enumerate(["Mango", "Mango", "Mango", "Apple", "Apple"]):
        client.post(
            f"/elections/{eid2}/votes",
            json={"voter_id": f"s{i}", "ranking": [ids2[choice]]},
        )
    results2 = client.get(f"/elections/{eid2}/results").get_json()
    mango_votes = next(
        c["votes"] for c in results2["rounds"][0]["counts"]
        if c["name"] == "Mango"
    )
    print(f"Election 2 (Snack Vote): {results2['total_ballots']} ballots, "
          f"{len(results2['rounds'])} round, "
          f"winner {results2['winner']['name']} "
          f"({mango_votes} of "
          f"{results2['total_ballots']} votes)")


if __name__ == "__main__":
    main()
