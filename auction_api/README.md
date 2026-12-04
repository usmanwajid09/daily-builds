# auction_api

A small Flask auction API: create auctions, place bids with a minimum
increment, and close auctions to declare a winner. Kept in memory (a
fresh store per `create_app()` call, nothing written to disk).

## Endpoints

| Method | Route | Description |
| --- | --- | --- |
| POST | `/auctions` | Create an auction: `{"title", "description"?, "starting_bid", "min_increment"?, "end_time"}` |
| GET | `/auctions` | List auctions; `?status=` filter (`open` / `closed`) |
| GET | `/auctions/<id>` | Fetch one auction |
| POST | `/auctions/<id>/bids` | Place a bid: `{"bidder", "amount"}` |
| GET | `/auctions/<id>/bids` | List bids in placement order |
| POST | `/auctions/<id>/close` | Close an auction; sets `winner` and `winning_bid` |

New auctions start `open` with `current_bid` equal to `starting_bid`,
`min_increment` defaulting to `1`, and no bids yet. `end_time` must be
an ISO 8601 datetime in the future.

## Bidding rules

- A bid must be at least `current_bid + min_increment` — anything
  lower returns JSON `400` naming the minimum.
- A bid on a closed auction, or one whose `end_time` has passed,
  returns JSON `409`.
- Closing an already-closed auction returns JSON `409`; bids after a
  close also return `409`.
- On close, `winner` is the highest bidder (`null` if no bids were
  placed) and `winning_bid` is the current bid.

Validation: missing/invalid fields return JSON `400`; an unknown
auction returns JSON `404`.

## Run

```bash
python auction_api/demo.py
python -m pytest tests/test_auction_api.py -v
```

Example output (`demo.py`):

```
Created auction #1: 'Vintage film camera' (starting bid 100, min increment 10, status open, current bid 100)
Bid of 105 (below 100 + 10) rejected: 400 {'error': 'bid must be at least 110 (current bid 100 + minimum increment 10)'}
Bid accepted: ali bid 110
Bid accepted: usman bid 150
Bid accepted: ali bid 175
Bids in placement order: [('ali', 110), ('usman', 150), ('ali', 175)]
Auction closed: winner 'ali', winning bid 175
Bid after close rejected: 409 {'error': 'auction is closed'}
Closing again rejected: 409 {'error': 'auction is already closed'}
Open auctions: 0
```
