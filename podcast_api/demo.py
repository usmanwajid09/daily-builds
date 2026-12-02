"""Demo for podcast_api: adds shows and episodes, subscribes, marks
episodes played, and prints progress and the unplayed queue.
Run from the repo root:

    python podcast_api/demo.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from podcast_api.app import create_app


def main():
    app = create_app()
    app.config["TESTING"] = True
    client = app.test_client()

    shows = [
        client.post("/shows", json={"title": "Code & Coffee", "host": "Usman"}).get_json(),
        client.post("/shows", json={"title": "ML Weekly", "host": "Ayesha"}).get_json(),
    ]
    print(f"Created {len(shows)} shows:")
    for s in shows:
        print(f"  - {s['title']} hosted by {s['host']}")

    episodes = [
        client.post(f"/shows/{shows[0]['id']}/episodes", json={"title": "Intro to Flask", "duration_min": 32}).get_json(),
        client.post(f"/shows/{shows[0]['id']}/episodes", json={"title": "Testing APIs", "duration_min": 45}).get_json(),
        client.post(f"/shows/{shows[0]['id']}/episodes", json={"title": "Deploying with Docker", "duration_min": 28}).get_json(),
        client.post(f"/shows/{shows[1]['id']}/episodes", json={"title": "Transformers explained", "duration_min": 52}).get_json(),
        client.post(f"/shows/{shows[1]['id']}/episodes", json={"title": "RAG in practice", "duration_min": 41}).get_json(),
    ]
    print(f"Added {len(episodes)} episodes across both shows.")

    client.post(f"/shows/{shows[0]['id']}/subscribe")
    client.post(f"/shows/{shows[1]['id']}/subscribe")
    client.post(f"/episodes/{episodes[0]['id']}/played")
    client.post(f"/episodes/{episodes[1]['id']}/played")
    client.post(f"/episodes/{episodes[3]['id']}/played")
    print("Subscribed to both shows; marked 3 episodes as played.")

    print("\nProgress per show:")
    for s in client.get("/shows").get_json():
        print(
            f"  - {s['title']}: {s['played_count']}/{s['episode_count']} played "
            f"({s['progress_pct']}%), subscribed={s['subscribed']}"
        )

    queue = client.get("/queue").get_json()
    print(f"\nUnplayed queue ({len(queue)} episode(s)):")
    for item in queue:
        print(f"  - {item['show_title']}: {item['title']} ({item['duration_min']} min)")


if __name__ == "__main__":
    main()
