"""Demo: post a gig, collect bids, award one, check freelancer earnings."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from freelance_gig_api.app import create_app


def main():
    client = create_app().test_client()

    gig = client.post("/gigs", json={
        "title": "Build a restaurant booking website",
        "description": "Landing page plus online table booking for a Lahore restaurant",
        "budget": 120000, "client": "NovaStack"}).get_json()
    print(f"Posted gig #{gig['id']}: {gig['title']} — budget Rs {gig['budget']} "
          f"(client {gig['client']})")

    bids = [
        ("Usman Wajid", 95000, "MERN stack, delivered in 2 weeks"),
        ("Ayesha Khan", 110000, "Next.js + booking calendar, 3 weeks"),
        ("Bilal Ahmed", 80000, "React + Flask booking API, 2 weeks"),
    ]
    for freelancer, amount, proposal in bids:
        bid = client.post(f"/gigs/{gig['id']}/bids", json={
            "freelancer": freelancer, "amount": amount,
            "proposal": proposal}).get_json()
        print(f"Bid #{bid['id']}: {bid['freelancer']} bid Rs {bid['amount']} — "
              f"{bid['proposal']}")

    gig = client.get(f"/gigs/{gig['id']}").get_json()
    print(f"Gig has {gig['bid_count']} bids; lowest bid Rs {gig['lowest_bid']}")

    awarded = client.post(f"/gigs/{gig['id']}/award",
                          json={"bid_id": 3}).get_json()
    print(f"Gig #{awarded['id']} awarded to bid #{awarded['awarded_bid_id']} "
          f"— status {awarded['status']}")
    for bid in awarded["bids"]:
        print(f"  Bid #{bid['id']} {bid['freelancer']}: Rs {bid['amount']} — "
              f"{bid['status']}")

    earnings = client.get("/freelancers/Bilal Ahmed/earnings").get_json()
    print(f"Bilal Ahmed: {earnings['awarded_gigs']} awarded gig(s), "
          f"total earnings Rs {earnings['total_earnings']}")
    earnings = client.get("/freelancers/Usman Wajid/earnings").get_json()
    print(f"Usman Wajid: {earnings['awarded_gigs']} awarded gig(s), "
          f"total earnings Rs {earnings['total_earnings']}")

    stats = client.get("/stats").get_json()
    print(f"Board: {stats['gig_count']} gig(s), {stats['open_gigs']} open, "
          f"{stats['awarded_gigs']} awarded, {stats['total_bids']} bids, "
          f"Rs {stats['total_awarded_value']} awarded value")


if __name__ == "__main__":
    main()
