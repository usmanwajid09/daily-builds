"""Demo: register donors, match compatible donors, enforce the 56-day gap."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from blood_donor_api.app import create_app

AS_OF = "2026-12-01"


def main():
    client = create_app().test_client()

    donors = [
        ("Ayesha Khan", "O-", "0300-1111111", "Lahore", None),
        ("Bilal Ahmed", "A+", "0300-2222222", "Lahore", "2026-09-01"),
        ("Sara Malik", "B+", "0300-3333333", "Karachi", None),
        ("Danish Raza", "O+", "0300-4444444", "Lahore", "2026-11-20"),
    ]
    for name, group, phone, city, last in donors:
        donor = client.post("/donors", json={
            "name": name, "blood_group": group, "phone": phone,
            "city": city, "last_donation_date": last}).get_json()
        print(f"Registered #{donor['id']}: {donor['name']} ({donor['blood_group']}) "
              f"in {donor['city']}, last donation: "
              f"{donor['last_donation_date'] or 'never'}")

    for recipient in ("A+", "AB+"):
        match = client.get(f"/match/{recipient}",
                           query_string={"as_of": AS_OF}).get_json()
        names = ", ".join(
            f"{d['name']} ({d['blood_group']})" for d in match["donors"])
        print(f"Recipient {recipient}: compatible groups "
              f"{', '.join(match['compatible_groups'])} -> "
              f"{match['donor_count']} eligible donor(s): {names or 'none'}")

    status = client.get("/donors/4/eligible",
                        query_string={"as_of": AS_OF}).get_json()
    print(f"Danish Raza eligible? {status['eligible']} — {status['reason']}; "
          f"next eligible {status['next_eligible_date']}")

    too_soon = client.post("/donors/4/donate", json={"date": AS_OF})
    print(f"Donating again on {AS_OF}: {too_soon.status_code} "
          f"{too_soon.get_json()['error']}")

    donated = client.post("/donors/1/donate", json={"date": AS_OF}).get_json()
    print(f"Ayesha Khan donated on {AS_OF}: total donations now "
          f"{donated['donation_count']}, last donation "
          f"{donated['last_donation_date']}")

    stats = client.get("/stats", query_string={"as_of": AS_OF}).get_json()
    print(f"Registry: {stats['donor_count']} donors, "
          f"{stats['eligible_count']} eligible, "
          f"{stats['total_donations']} donations recorded")
    for group, counts in sorted(stats["by_group"].items()):
        print(f"  {group}: {counts['eligible']}/{counts['total']} eligible")


if __name__ == "__main__":
    main()
