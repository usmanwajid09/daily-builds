# newsletter_api

Newsletter API: subscribe/unsubscribe with email validation and dedupe,
campaigns, simulated sends, and open tracking. Flask + stdlib only,
in-memory storage (fresh on every `create_app()` call).

## Endpoints

| Method | Path | Description |
| --- | --- | --- |
| POST | `/subscribers` | Subscribe `{"email", "name"?}` — 201, 400 bad email, 409 already subscribed |
| GET | `/subscribers` | List subscribers; `?status=subscribed\|unsubscribed` |
| GET | `/subscribers/<id>` | Fetch one subscriber — 404 if unknown |
| POST | `/subscribers/<id>/unsubscribe` | Unsubscribe — 409 if already unsubscribed |
| POST | `/subscribers/<id>/resubscribe` | Subscribe again — 409 if already subscribed |
| DELETE | `/subscribers/<id>` | Delete a subscriber |
| POST | `/campaigns` | Create a campaign `{"subject", "body"}` — 201 |
| GET | `/campaigns` | List campaigns |
| GET | `/campaigns/<id>` | Fetch one campaign |
| POST | `/campaigns/<id>/send` | Send (simulated) to all subscribed — 409 if already sent |
| POST | `/campaigns/<id>/open` | Record an open `{"subscriber_id"}` — 409 if already opened |
| GET | `/campaigns/<id>/stats` | Sent count, opens, open rate |
| GET | `/stats` | Subscriber and campaign counts |

Re-subscribing an unsubscribed email with `POST /subscribers` reactivates
the same record (200) instead of creating a duplicate.

## How to run

```bash
python newsletter_api/demo.py
python -m pytest tests/test_newsletter_api.py -q
```

## Example output

```
Subscribed #1: usman@example.com (Usman)
Subscribed #2: hamza@example.com (Hamza)
Subscribed #3: iqra@example.com (Iqra)
Duplicate subscribe -> 409 email usman@example.com is already subscribed
Invalid email -> 400 email must be a valid email address
Unsubscribed #3: status is now unsubscribed
Created campaign #1: 'November update'
Sent campaign #1 to 2 subscribers (1 unsubscribed, so not 3)
Subscriber #1 opened it: 1 opens so far
Subscriber #2 opened it: 2 opens so far
Campaign stats: 2 sent, 2 opens, open rate 1.0
Totals: 2 subscribed, 1 unsubscribed, 1 campaign sent
```

17 tests, all passing.
