"""Demo: park a few cars, bill them on exit, print revenue."""
try:
    from .parking_garage_api import create_app
except ImportError:
    from parking_garage_api import create_app


def main():
    client = create_app().test_client()
    visits = [
        ("LEA-101", "standard", "2026-12-27T09:00:00", "2026-12-27T12:30:00"),
        ("EV-202", "ev", "2026-12-27T08:00:00", "2026-12-27T18:00:00"),
        ("ACC-303", "accessible", "2026-12-26T09:00:00", "2026-12-27T11:00:00"),
        ("LEA-404", "standard", "2026-12-27T10:00:00", None),  # still parked
    ]
    for plate, spot, entry, exit_ in visits:
        t = client.post("/tickets/entry",
                        json={"plate": plate, "spot_type": spot,
                              "entry_time": entry}).get_json()
        if exit_:
            t = client.post(f"/tickets/{t['id']}/exit",
                            json={"exit_time": exit_}).get_json()
            print(f"{plate} ({spot}): {t['hours_billed']}h billed "
                  f"-> ${t['charge']:.2f}")
        else:
            print(f"{plate} ({spot}): still parked")
    occ = client.get("/occupancy").get_json()
    s = client.get("/summary").get_json()
    print(f"Occupied: {occ['total_occupied']}/{occ['total_capacity']}  "
          f"Revenue: ${s['revenue']:.2f}")


if __name__ == "__main__":
    main()
