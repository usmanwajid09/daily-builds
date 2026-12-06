"""Tests for the pharmacy_api Flask app, using Flask's test client."""
import pytest

from pharmacy_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


PARACETAMOL = {
    "name": "Paracetamol",
    "price": 150,
    "stock": 10,
    "low_stock_threshold": 5,
}

AMOXICILLIN = {
    "name": "Amoxicillin",
    "price": 450,
    "stock": 3,
    "low_stock_threshold": 5,
}


def _make_medicine(client, **overrides):
    payload = {**PARACETAMOL, **overrides}
    resp = client.post("/medicines", json=payload)
    assert resp.status_code == 201
    return resp.get_json()


def _make_prescription(client, items, **overrides):
    payload = {
        "doctor_name": "Dr. Ayesha Khan",
        "patient_name": "Usman Wajid",
        "items": items,
        **overrides,
    }
    resp = client.post("/prescriptions", json=payload)
    assert resp.status_code == 201
    return resp.get_json()


def test_create_medicine_returns_201_with_id(client):
    resp = client.post("/medicines", json=PARACETAMOL)
    assert resp.status_code == 201
    assert resp.get_json() == {"id": 1, **PARACETAMOL}


def test_create_medicine_defaults_threshold_to_5(client):
    resp = client.post(
        "/medicines",
        json={"name": "Aspirin", "price": 100, "stock": 20},
    )
    assert resp.status_code == 201
    assert resp.get_json()["low_stock_threshold"] == 5


def test_create_medicine_rejects_bad_inputs(client):
    assert client.post(
        "/medicines", json={**PARACETAMOL, "name": " "}
    ).status_code == 400
    assert client.post(
        "/medicines", json={**PARACETAMOL, "name": ""}
    ).status_code == 400
    assert client.post(
        "/medicines", json={**PARACETAMOL, "price": 0}
    ).status_code == 400
    assert client.post(
        "/medicines", json={**PARACETAMOL, "price": -50}
    ).status_code == 400
    assert client.post(
        "/medicines", json={**PARACETAMOL, "price": "cheap"}
    ).status_code == 400
    assert client.post(
        "/medicines", json={**PARACETAMOL, "stock": -1}
    ).status_code == 400
    assert client.post(
        "/medicines", json={**PARACETAMOL, "stock": 2.5}
    ).status_code == 400
    assert client.post(
        "/medicines", json={**PARACETAMOL, "low_stock_threshold": -1}
    ).status_code == 400


def test_get_medicine_missing_returns_404(client):
    resp = client.get("/medicines/99")
    assert resp.status_code == 404
    assert "error" in resp.get_json()


def test_list_medicines(client):
    _make_medicine(client)
    _make_medicine(client, **AMOXICILLIN)
    medicines = client.get("/medicines").get_json()
    assert [m["name"] for m in medicines] == ["Paracetamol", "Amoxicillin"]


def test_adjust_stock_adds_and_removes(client):
    medicine = _make_medicine(client)
    resp = client.patch(
        f"/medicines/{medicine['id']}/stock", json={"adjust": 5}
    )
    assert resp.status_code == 200
    assert resp.get_json()["stock"] == 15
    resp = client.patch(
        f"/medicines/{medicine['id']}/stock", json={"adjust": -4}
    )
    assert resp.status_code == 200
    assert resp.get_json()["stock"] == 11


def test_adjust_stock_below_zero_returns_400(client):
    medicine = _make_medicine(client)
    resp = client.patch(
        f"/medicines/{medicine['id']}/stock", json={"adjust": -11}
    )
    assert resp.status_code == 400
    assert client.get(f"/medicines/{medicine['id']}").get_json()["stock"] == 10


def test_adjust_stock_missing_medicine_returns_404(client):
    resp = client.patch("/medicines/99/stock", json={"adjust": 1})
    assert resp.status_code == 404


def test_adjust_stock_rejects_non_integer(client):
    medicine = _make_medicine(client)
    assert client.patch(
        f"/medicines/{medicine['id']}/stock", json={"adjust": 1.5}
    ).status_code == 400
    assert client.patch(
        f"/medicines/{medicine['id']}/stock", json={}
    ).status_code == 400


def test_low_stock_alerts_only_threshold_breaches(client):
    _make_medicine(client)
    amox = _make_medicine(client, **AMOXICILLIN)
    low = client.get("/medicines/low-stock").get_json()
    assert len(low) == 1
    assert low[0]["id"] == amox["id"]
    assert low[0]["alert"] is True


def test_create_prescription_snapshots_prices_and_total(client):
    para = _make_medicine(client)
    amox = _make_medicine(client, **AMOXICILLIN)
    prescription = _make_prescription(
        client,
        [
            {"medicine_id": para["id"], "quantity": 2},
            {"medicine_id": amox["id"], "quantity": 1},
        ],
    )
    assert prescription["status"] == "pending"
    assert prescription["total_cost"] == 2 * 150 + 1 * 450
    assert prescription["items"] == [
        {
            "medicine_id": para["id"],
            "quantity": 2,
            "unit_price": 150,
            "line_total": 300,
        },
        {
            "medicine_id": amox["id"],
            "quantity": 1,
            "unit_price": 450,
            "line_total": 450,
        },
    ]


def test_create_prescription_rejects_bad_inputs(client):
    para = _make_medicine(client)
    assert client.post(
        "/prescriptions",
        json={
            "doctor_name": "",
            "patient_name": "Usman Wajid",
            "items": [{"medicine_id": para["id"], "quantity": 1}],
        },
    ).status_code == 400
    assert client.post(
        "/prescriptions",
        json={
            "doctor_name": "Dr. Ayesha Khan",
            "patient_name": "Usman Wajid",
            "items": [],
        },
    ).status_code == 400
    assert client.post(
        "/prescriptions",
        json={
            "doctor_name": "Dr. Ayesha Khan",
            "patient_name": "Usman Wajid",
            "items": [{"medicine_id": para["id"], "quantity": 0}],
        },
    ).status_code == 400
    assert client.post(
        "/prescriptions",
        json={
            "doctor_name": "Dr. Ayesha Khan",
            "patient_name": "Usman Wajid",
            "items": [{"medicine_id": para["id"], "quantity": -2}],
        },
    ).status_code == 400


def test_create_prescription_unknown_medicine_returns_404(client):
    resp = client.post(
        "/prescriptions",
        json={
            "doctor_name": "Dr. Ayesha Khan",
            "patient_name": "Usman Wajid",
            "items": [{"medicine_id": 99, "quantity": 1}],
        },
    )
    assert resp.status_code == 404


def test_get_prescription_missing_returns_404(client):
    assert client.get("/prescriptions/99").status_code == 404


def test_dispense_decrements_stock_and_sets_status(client):
    para = _make_medicine(client)
    amox = _make_medicine(client, **AMOXICILLIN)
    prescription = _make_prescription(
        client,
        [
            {"medicine_id": para["id"], "quantity": 2},
            {"medicine_id": amox["id"], "quantity": 1},
        ],
    )
    resp = client.post(f"/prescriptions/{prescription['id']}/dispense")
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "dispensed"
    medicines = client.get("/medicines").get_json()
    assert medicines[0]["stock"] == 8
    assert medicines[1]["stock"] == 2


def test_dispense_insufficient_stock_returns_409(client):
    amox = _make_medicine(client, **AMOXICILLIN)
    prescription = _make_prescription(
        client, [{"medicine_id": amox["id"], "quantity": 5}]
    )
    resp = client.post(f"/prescriptions/{prescription['id']}/dispense")
    assert resp.status_code == 409
    assert "Amoxicillin" in resp.get_json()["error"]
    assert client.get("/prescriptions/" + str(prescription["id"])).get_json()[
        "status"
    ] == "pending"
    assert client.get(f"/medicines/{amox['id']}").get_json()["stock"] == 3


def test_dispense_already_dispensed_returns_409(client):
    para = _make_medicine(client)
    prescription = _make_prescription(
        client, [{"medicine_id": para["id"], "quantity": 1}]
    )
    assert client.post(
        f"/prescriptions/{prescription['id']}/dispense"
    ).status_code == 200
    resp = client.post(f"/prescriptions/{prescription['id']}/dispense")
    assert resp.status_code == 409


def test_cancel_pending_then_cancel_dispensed_returns_409(client):
    para = _make_medicine(client)
    pending = _make_prescription(
        client, [{"medicine_id": para["id"], "quantity": 1}]
    )
    resp = client.post(f"/prescriptions/{pending['id']}/cancel")
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "cancelled"

    dispensed = _make_prescription(
        client, [{"medicine_id": para["id"], "quantity": 1}]
    )
    assert client.post(
        f"/prescriptions/{dispensed['id']}/dispense"
    ).status_code == 200
    resp = client.post(f"/prescriptions/{dispensed['id']}/cancel")
    assert resp.status_code == 409


def test_cancel_missing_prescription_returns_404(client):
    assert client.post("/prescriptions/99/cancel").status_code == 404


def test_list_prescriptions(client):
    para = _make_medicine(client)
    _make_prescription(client, [{"medicine_id": para["id"], "quantity": 1}])
    _make_prescription(client, [{"medicine_id": para["id"], "quantity": 2}])
    prescriptions = client.get("/prescriptions").get_json()
    assert len(prescriptions) == 2
    assert prescriptions[0]["total_cost"] == 150
    assert prescriptions[1]["total_cost"] == 300
