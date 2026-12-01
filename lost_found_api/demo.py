"""Demo: report a lost wallet, report found items, match, claim, approve."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lost_found_api.app import create_app


def main():
    client = create_app().test_client()

    lost = client.post("/reports/lost", json={
        "name": "Black leather wallet",
        "description": "black leather wallet with student card and cash",
        "location": "FAST Lahore cafeteria", "person": "Usman",
        "date": "2026-11-30"}).get_json()
    print(f"Lost report #{lost['id']}: {lost['name']} at {lost['location']} "
          f"({lost['person']}, {lost['date']})")

    found_items = [
        ("Black leather wallet", "black wallet with cards inside",
         "FAST Lahore cafeteria", "Ayesha"),
        ("Blue water bottle", "blue steel water bottle",
         "FAST Lahore library", "Bilal"),
    ]
    for name, description, location, finder in found_items:
        found = client.post("/reports/found", json={
            "name": name, "description": description, "location": location,
            "person": finder, "date": "2026-12-01"}).get_json()
        print(f"Found report #{found['id']}: {found['name']} at "
              f"{found['location']} (found by {found['person']})")

    matches = client.get(f"/matches/{lost['id']}").get_json()
    print(f"Matches for lost wallet: {matches['match_count']} candidate(s)")
    for match in matches["matches"]:
        item = match["found_report"]
        print(f"  #{item['id']} {item['name']} — score {match['score']}, "
              f"shared keywords: {', '.join(match['shared_keywords'])}")

    claim = client.post("/claims", json={
        "lost_report_id": lost["id"], "found_report_id": 2,
        "claimer": "Usman"}).get_json()
    print(f"Claim #{claim['id']} created: lost #{claim['lost_report_id']} "
          f"-> found #{claim['found_report_id']}, status {claim['status']}, "
          f"match score {claim['score']}")

    approved = client.post(f"/claims/{claim['id']}/approve").get_json()
    print(f"Claim #{approved['id']} {approved['status']}")
    wallet = client.get(f"/reports/{lost['id']}").get_json()
    found_wallet = client.get("/reports/2").get_json()
    print(f"Lost report status: {wallet['status']}, "
          f"found report status: {found_wallet['status']}")

    stats = client.get("/stats").get_json()
    print(f"Stats: {stats['lost_reports']} lost, {stats['found_reports']} found, "
          f"{stats['returned']} returned, {stats['pending_claims']} pending claims")


if __name__ == "__main__":
    main()
