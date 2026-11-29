"""Demo: check visitors in, check one out, list who is still on site."""
import os
import sys
from datetime import date

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from visitor_log_api.app import create_app


def main():
    client = create_app().test_client()
    today = date.today().isoformat()

    visitors = [
        ("Ayesha Khan", "Job interview", "Usman Wajid", "NovaStack"),
        ("Bilal Ahmed", "Delivery", "Reception", "TCS Courier"),
        ("Sara Malik", "Client meeting", "Usman Wajid", "Acme Corp"),
    ]
    for name, purpose, host, company in visitors:
        visit = client.post("/visitors", json={
            "name": name, "purpose": purpose, "host": host, "company": company,
        }).get_json()
        print(f"Checked in #{visit['id']}: {visit['name']} ({visit['purpose']}) "
              f"to see {visit['host']} at {visit['check_in']}")

    on_site = client.get("/visitors/on-site").get_json()
    print(f"Currently on site: {len(on_site)} visitors")

    out = client.post("/visitors/2/check-out").get_json()
    print(f"Checked out #{out['id']}: {out['name']} after "
          f"{out['duration_minutes']} minutes on site")

    again = client.post("/visitors/2/check-out")
    print(f"Second check-out -> {again.status_code} "
          f"{again.get_json()['error']}")

    on_site = client.get("/visitors/on-site").get_json()
    print(f"Still on site: {len(on_site)} visitors "
          f"({', '.join(v['name'] for v in on_site)})")

    history = client.get(f"/visitors?date={today}").get_json()
    print(f"Visit history for {today}: {len(history)} visits")

    stats = client.get("/stats").get_json()
    print(f"Stats: {stats['total_visits']} total visits, "
          f"{stats['currently_on_site']} on site, "
          f"{stats['checked_out']} checked out")


if __name__ == "__main__":
    main()
