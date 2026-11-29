"""Demo: subscribe, dedupe, unsubscribe, run a campaign and track opens."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from newsletter_api.app import create_app


def main():
    client = create_app().test_client()

    for email, name in [("usman@example.com", "Usman"),
                        ("hamza@example.com", "Hamza"),
                        ("iqra@example.com", "Iqra")]:
        sub = client.post("/subscribers", json={"email": email, "name": name}).get_json()
        print(f"Subscribed #{sub['id']}: {sub['email']} ({sub['name']})")

    dup = client.post("/subscribers", json={"email": "usman@example.com"})
    print(f"Duplicate subscribe -> {dup.status_code} {dup.get_json()['error']}")

    bad = client.post("/subscribers", json={"email": "not-an-email"})
    print(f"Invalid email -> {bad.status_code} {bad.get_json()['error']}")

    unsub = client.post("/subscribers/3/unsubscribe").get_json()
    print(f"Unsubscribed #{unsub['id']}: status is now {unsub['status']}")

    campaign = client.post(
        "/campaigns",
        json={"subject": "November update", "body": "Hello from NovaStack!"},
    ).get_json()
    print(f"Created campaign #{campaign['id']}: {campaign['subject']!r}")

    sent = client.post(f"/campaigns/{campaign['id']}/send").get_json()
    print(f"Sent campaign #{sent['id']} to {sent['sent_count']} subscribers "
          f"(1 unsubscribed, so not 3)")

    for sub_id in (1, 2):
        opened = client.post(
            f"/campaigns/{campaign['id']}/open", json={"subscriber_id": sub_id}
        ).get_json()
        print(f"Subscriber #{sub_id} opened it: {opened['opens']} opens so far")

    stats = client.get(f"/campaigns/{campaign['id']}/stats").get_json()
    print(f"Campaign stats: {stats['sent_count']} sent, {stats['opens']} opens, "
          f"open rate {stats['open_rate']}")

    totals = client.get("/stats").get_json()
    print(f"Totals: {totals['subscribed']} subscribed, "
          f"{totals['unsubscribed']} unsubscribed, "
          f"{totals['sent_campaigns']} campaign sent")


if __name__ == "__main__":
    main()
