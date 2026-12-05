# EV Charging API

A tiny REST API for EV charging stations, built with Flask. Stations
live in an in-memory store (fresh on every app start — nothing is
written to disk), so it is ideal for learning REST patterns and for
testing with Flask's test client.

## What it does

- Create charging stations with a per-kWh rate, and add connectors
  (CCS, CHAdeMO, Type2, ...) with a power rating.
- Start a charging session on an available connector — the connector
  flips to `in_use` while the session is active.
- Stop a session with the metered `kwh_delivered`; the API bills
  `cost = kwh_delivered x rate_per_kwh` (rounded to 2 decimals),
  marks the session `completed`, and frees the connector.
- Check a station's live availability (total / available / in-use
  connectors).

Stopping requires `kwh_delivered`: the caller (charger / meter)
reports the energy actually delivered, so billing uses measured
energy rather than an estimate from elapsed time.

## Usage

```bash
python ev_charging_api/demo.py
```

The demo creates a station (rate $0.50/kWh), adds a 150 kW CCS
connector, starts a session, stops it after 20 kWh, and prints the
$10.00 bill — no server is started, it uses Flask's test client.

To run the app for real:

```bash
flask --app "ev_charging_api.app:create_app" run
```

## API

| Method | Route | Description |
| ------ | ----- | ----------- |
| POST | `/stations` | Create a station: `{"name": str, "location": str, "rate_per_kwh": number > 0}` |
| GET | `/stations` | List all stations |
| GET | `/stations/<id>` | Fetch one station (with its connectors) |
| POST | `/stations/<id>/connectors` | Add a connector: `{"type": str, "power_kw": number > 0}` |
| GET | `/stations/<id>/availability` | `{"total_connectors", "available", "in_use"}` |
| POST | `/sessions` | Start a session: `{"station_id": int, "connector_id": int, "vehicle_id": str}` |
| GET | `/sessions` | List all sessions |
| GET | `/sessions/<id>` | Fetch one session |
| POST | `/sessions/<id>/stop` | Stop a session: `{"kwh_delivered": number > 0}` — bills and frees the connector |

A station looks like
`{"id": 1, "name": "Downtown Fast Charge", "location": "123 Main St, Lahore", "rate_per_kwh": 0.5, "connectors": [{"id": 1, "type": "CCS", "power_kw": 150, "status": "available"}]}`.

A session looks like
`{"id": 1, "station_id": 1, "connector_id": 1, "vehicle_id": "EV-1234", "status": "active", "start_time": "...", "end_time": null, "kwh_delivered": null, "cost": null}`.

Validation errors return `400` with `{"error": "..."}`; unknown
stations, connectors, or sessions return `404`; starting a session
on a connector that is already `in_use` returns `409`; stopping an
already-completed session returns `400`.

## Example output

```
Created station: {'id': 1, 'name': 'Downtown Fast Charge', 'location': '123 Main St, Lahore', 'rate_per_kwh': 0.5, 'connectors': []}
Added connector: {'id': 1, 'type': 'CCS', 'power_kw': 150, 'status': 'available'}
Availability before session: {'station_id': 1, 'total_connectors': 1, 'available': 1, 'in_use': 0}
Started session: {'id': 1, 'station_id': 1, 'connector_id': 1, 'vehicle_id': 'EV-1234', 'status': 'active', 'start_time': '...', 'end_time': None, 'kwh_delivered': None, 'cost': None}
Availability during session: {'station_id': 1, 'total_connectors': 1, 'available': 0, 'in_use': 1}
Stopped session: {'id': 1, 'station_id': 1, 'connector_id': 1, 'vehicle_id': 'EV-1234', 'status': 'completed', 'start_time': '...', 'end_time': '...', 'kwh_delivered': 20, 'cost': 10.0}
Billed: 20 kWh at $0.50/kWh = $10.00
Availability after session: {'station_id': 1, 'total_connectors': 1, 'available': 1, 'in_use': 0}
```

## Run tests

```bash
python -m pytest tests/test_ev_charging_api.py -v
```
