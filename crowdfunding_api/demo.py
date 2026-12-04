"""Demo: create a campaign, pledge toward its goal, fund it, and hit the
rejection paths (over-pledge, pledge to a funded campaign, pledge after
the deadline)."""
import os
import sys
import time
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from crowdfunding_api.app import create_app


def _future(seconds):
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).isoformat()


def main():
    client = create_app().test_client()

    campaign = client.post(
        "/campaigns",
        json={
            "title": "Community Garden",
            "description": "Raised beds and a tool shed for the neighbourhood.",
            "goal": 1000,
            "deadline": _future(3600),
        },
    ).get_json()
    print(f"Created campaign #{campaign['id']}: {campaign['title']!r} "
          f"(goal {campaign['goal']}, status {campaign['status']}, "
          f"{campaign['percent_funded']}% funded)")

    p1 = client.post(
        f"/campaigns/{campaign['id']}/pledges",
        json={"backer": "Ayesha", "amount": 250},
    ).get_json()
    print(f"Pledge #{p1['id']}: {p1['backer']} pledged {p1['amount']}")

    after_first = client.get(f"/campaigns/{campaign['id']}").get_json()
    print(f"After first pledge: raised {after_first['raised']} of "
          f"{after_first['goal']} -> {after_first['percent_funded']}% funded")

    too_much = client.post(
        f"/campaigns/{campaign['id']}/pledges",
        json={"backer": "Bilal", "amount": 800},
    )
    print(f"Over-pledge (800, only 750 remaining) rejected: "
          f"{too_much.status_code} {too_much.get_json()}")

    p2 = client.post(
        f"/campaigns/{campaign['id']}/pledges",
        json={"backer": "Bilal", "amount": 750},
    ).get_json()
    print(f"Pledge #{p2['id']}: {p2['backer']} pledged {p2['amount']} "
          f"(the exact remaining amount)")

    funded = client.get(f"/campaigns/{campaign['id']}").get_json()
    print(f"After second pledge: raised {funded['raised']} of "
          f"{funded['goal']} -> {funded['percent_funded']}% funded, "
          f"status {funded['status']}")

    late = client.post(
        f"/campaigns/{campaign['id']}/pledges",
        json={"backer": "Chen", "amount": 10},
    )
    print(f"Pledge to a funded campaign rejected: {late.status_code} "
          f"{late.get_json()}")

    backers = client.get(f"/campaigns/{campaign['id']}/pledges").get_json()
    print(f"Backers (newest first): "
          f"{[(p['backer'], p['amount']) for p in backers]}")

    expiring = client.post(
        "/campaigns",
        json={"title": "Flash Sale", "goal": 100, "deadline": _future(1)},
    ).get_json()
    time.sleep(1.2)
    expired = client.get(f"/campaigns/{expiring['id']}").get_json()
    print(f"Past-deadline campaign reports status: {expired['status']}")
    late_pledge = client.post(
        f"/campaigns/{expiring['id']}/pledges",
        json={"backer": "Dana", "amount": 10},
    )
    print(f"Pledge after deadline rejected: {late_pledge.status_code} "
          f"{late_pledge.get_json()}")

    funded_only = client.get(
        "/campaigns", query_string={"status": "funded"}
    ).get_json()
    print(f"Funded campaigns: {len(funded_only)} "
          f"({[c['title'] for c in funded_only]})")


if __name__ == "__main__":
    main()
