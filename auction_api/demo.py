"""Demo: create an auction, place bids, reject a low bid, close it."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from auction_api.app import create_app

FUTURE = "2030-06-01T12:00:00Z"


def main():
    client = create_app().test_client()

    auction = client.post(
        "/auctions",
        json={
            "title": "Vintage film camera",
            "description": "35mm rangefinder, fully working.",
            "starting_bid": 100,
            "min_increment": 10,
            "end_time": FUTURE,
        },
    ).get_json()
    print(f"Created auction #{auction['id']}: {auction['title']!r} "
          f"(starting bid {auction['starting_bid']}, "
          f"min increment {auction['min_increment']}, "
          f"status {auction['status']}, current bid {auction['current_bid']})")

    low = client.post(
        f"/auctions/{auction['id']}/bids", json={"bidder": "ali", "amount": 105}
    )
    print(f"Bid of 105 (below 100 + 10) rejected: {low.status_code} "
          f"{low.get_json()}")

    for bidder, amount in (("ali", 110), ("usman", 150), ("ali", 175)):
        bid = client.post(
            f"/auctions/{auction['id']}/bids",
            json={"bidder": bidder, "amount": amount},
        ).get_json()
        print(f"Bid accepted: {bid['bidder']} bid {bid['amount']}")

    bids = client.get(f"/auctions/{auction['id']}/bids").get_json()
    print(f"Bids in placement order: "
          f"{[(b['bidder'], b['amount']) for b in bids]}")

    closed = client.post(f"/auctions/{auction['id']}/close").get_json()
    print(f"Auction closed: winner {closed['winner']!r}, "
          f"winning bid {closed['winning_bid']}")

    late = client.post(
        f"/auctions/{auction['id']}/bids", json={"bidder": "usman", "amount": 200}
    )
    print(f"Bid after close rejected: {late.status_code} {late.get_json()}")

    again = client.post(f"/auctions/{auction['id']}/close")
    print(f"Closing again rejected: {again.status_code} {again.get_json()}")

    open_auctions = client.get("/auctions", query_string={"status": "open"}).get_json()
    print(f"Open auctions: {len(open_auctions)}")


if __name__ == "__main__":
    main()
