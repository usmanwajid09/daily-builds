"""Tests for childcare_api, using Flask's test client."""
import pytest

from childcare_api.app import age_group_for, create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


@pytest.fixture
def small_client():
    app = create_app(capacities={"infant": 1, "toddler": 1, "preschool": 1})
    app.config["TESTING"] = True
    return app.test_client()


def _register(client, name="Ayaan", **over):
    payload = {"name": name, "age": 1, "guardian_name": "Fatima", **over}
    return client.post("/children", json=payload)


def test_age_group_for():
    assert age_group_for(0) == "infant"
    assert age_group_for(1) == "infant"
    assert age_group_for(2) == "toddler"
    assert age_group_for(3) == "toddler"
    assert age_group_for(4) == "preschool"
    assert age_group_for(5) == "preschool"
    assert age_group_for(6) is None
    assert age_group_for(-1) is None
    assert age_group_for("3") is None


def test_register_child_enrolled(client):
    resp = _register(client)
    assert resp.status_code == 201
    child = resp.get_json()
    assert child["age_group"] == "infant" and child["status"] == "enrolled"
    assert client.get(f"/children/{child['id']}").get_json() == child
    assert len(client.get("/children").get_json()) == 1


def test_age_validation(client):
    for age in (-1, 6, "3", 2.5, None, True):
        assert _register(client, age=age).status_code == 400, age


def test_register_validation_and_duplicate(client):
    assert _register(client, name="").status_code == 400
    assert _register(client, guardian_name=" ").status_code == 400
    assert client.post("/children", json="nope").status_code == 400
    _register(client)
    assert _register(client, name="ayaan").status_code == 409
    # Same child name with a different guardian is a different registration.
    assert _register(client, guardian_name="Other").status_code == 201
    assert client.get("/children/99").status_code == 404


def test_waitlist_when_room_full(small_client):
    first = _register(small_client).get_json()
    second = _register(small_client, name="Zara",
                       guardian_name="Bilal").get_json()
    assert first["status"] == "enrolled"
    assert second["status"] == "waitlisted"
    waitlist = small_client.get("/waitlist").get_json()
    assert [c["name"] for c in waitlist] == ["Zara"]


def test_capacity_is_per_age_group(small_client):
    _register(small_client)  # fills infant room
    toddler = _register(small_client, name="Omar", age=3,
                        guardian_name="Sana").get_json()
    assert toddler["age_group"] == "toddler"
    assert toddler["status"] == "enrolled"


def test_withdraw_promotes_waitlist(small_client):
    first = _register(small_client).get_json()
    _register(small_client, name="Zara", guardian_name="Bilal")
    resp = small_client.post(f"/children/{first['id']}/withdraw")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["status"] == "withdrawn"
    assert body["promoted"]["name"] == "Zara"
    assert body["promoted"]["status"] == "enrolled"
    assert small_client.get("/waitlist").get_json() == []


def test_withdraw_promotes_in_order(small_client):
    first = _register(small_client).get_json()
    _register(small_client, name="Zara", guardian_name="Bilal")
    _register(small_client, name="Mia", guardian_name="Noor")
    body = small_client.post(f"/children/{first['id']}/withdraw").get_json()
    assert body["promoted"]["name"] == "Zara"
    waitlist = small_client.get("/waitlist").get_json()
    assert [c["name"] for c in waitlist] == ["Mia"]


def test_withdraw_waitlisted_promotes_nobody(small_client):
    _register(small_client)
    waiting = _register(small_client, name="Zara",
                        guardian_name="Bilal").get_json()
    body = small_client.post(f"/children/{waiting['id']}/withdraw").get_json()
    assert body["status"] == "withdrawn" and body["promoted"] is None
    roster = small_client.get("/roster").get_json()
    assert [c["name"] for c in roster["infant"]] == ["Ayaan"]


def test_double_withdraw_conflict(client):
    child = _register(client).get_json()
    client.post(f"/children/{child['id']}/withdraw")
    assert client.post(f"/children/{child['id']}/withdraw").status_code == 409
    assert client.post("/children/99/withdraw").status_code == 404


def test_roster_grouped_by_age_group(client):
    _register(client)
    _register(client, name="Omar", age=3, guardian_name="Sana")
    _register(client, name="Lena", age=5, guardian_name="Iris")
    roster = client.get("/roster").get_json()
    assert [c["name"] for c in roster["infant"]] == ["Ayaan"]
    assert [c["name"] for c in roster["toddler"]] == ["Omar"]
    assert [c["name"] for c in roster["preschool"]] == ["Lena"]


def test_list_children_filters(small_client):
    _register(small_client)
    _register(small_client, name="Zara", guardian_name="Bilal")
    _register(small_client, name="Omar", age=3, guardian_name="Sana")
    enrolled = small_client.get("/children?status=enrolled").get_json()
    assert [c["name"] for c in enrolled] == ["Ayaan", "Omar"]
    infants = small_client.get("/children?age_group=infant").get_json()
    assert [c["name"] for c in infants] == ["Ayaan", "Zara"]
    assert small_client.get("/children?status=nope").status_code == 400
    assert small_client.get("/children?age_group=nope").status_code == 400


def test_summary(small_client):
    _register(small_client)
    _register(small_client, name="Zara", guardian_name="Bilal")
    _register(small_client, name="Omar", age=3, guardian_name="Sana")
    summary = small_client.get("/summary").get_json()
    assert summary["capacities"] == {"infant": 1, "toddler": 1,
                                     "preschool": 1}
    assert summary["enrolled"] == {"infant": 1, "toddler": 1,
                                   "preschool": 0}
    assert summary["waitlisted"]["infant"] == 1
    assert summary["total_enrolled"] == 2
    assert summary["total_waitlisted"] == 1


def test_invalid_capacities_rejected():
    with pytest.raises(ValueError):
        create_app(capacities={"teen": 2})
    with pytest.raises(ValueError):
        create_app(capacities={"infant": -1})
