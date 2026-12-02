# podcast_api

A small Flask REST API for podcast subscriptions: shows with episodes,
subscribe/unsubscribe, marking episodes as played, progress per show,
and an unplayed queue of subscribed shows.

All data lives in memory — nothing is written to disk — and every response
is JSON.

## Endpoints

| Method | Path | Description |
| ------ | ---- | ----------- |
| POST | `/shows` | Add a show: `{"title", "host"}` |
| GET | `/shows` | List shows with episode/played counts, progress % and subscription state |
| GET | `/shows/<id>` | One show with its episodes |
| POST | `/shows/<id>/episodes` | Add an episode: `{"title", "duration_min"}` |
| POST | `/shows/<id>/subscribe` | Subscribe to a show |
| POST | `/shows/<id>/unsubscribe` | Unsubscribe from a show |
| POST | `/episodes/<id>/played` | Mark an episode as played |
| GET | `/queue` | Unplayed episodes of subscribed shows, in order |

Errors: `400` for bad input (missing title/host, non-positive duration),
`404` for a missing show or episode, `409` for subscribing twice,
unsubscribing when not subscribed, or marking an already-played episode.

## How to run

```bash
python podcast_api/demo.py
```

Or start the API yourself:

```python
from podcast_api.app import create_app
app = create_app()
app.run(port=5000)
```

## Example output

```
Created 2 shows:
  - Code & Coffee hosted by Usman
  - ML Weekly hosted by Ayesha
Added 5 episodes across both shows.
Subscribed to both shows; marked 3 episodes as played.

Progress per show:
  - Code & Coffee: 2/3 played (66.7%), subscribed=True
  - ML Weekly: 1/2 played (50.0%), subscribed=True

Unplayed queue (2 episode(s)):
  - Code & Coffee: Deploying with Docker (28 min)
  - ML Weekly: RAG in practice (41 min)
```

## Tests

```bash
python -m pytest tests/test_podcast_api.py -q
```

9 tests: show creation and validation, episode adding, subscribe/
unsubscribe flow (including 409s), marking episodes played and per-show
progress, and the unplayed queue.
