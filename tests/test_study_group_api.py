"""Tests for study_group_api."""
import os
import sys
from datetime import date, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from study_group_api.app import create_app


@pytest.fixture
def client():
    return create_app().test_client()


@pytest.fixture
def group(client):
    return client.post("/groups", json={
        "name": "Compiler Crew", "subject": "Compiler Construction",
        "max_members": 2}).get_json()


def test_create_and_list_groups(client):
    r = client.post("/groups", json={
        "name": "Compiler Crew", "subject": "Compiler Construction"})
    assert r.status_code == 201
    assert r.get_json()["member_count"] == 0
    groups = client.get("/groups").get_json()
    assert len(groups) == 1
    assert client.get("/groups?subject=compiler construction").get_json()
    assert client.get("/groups?subject=Physics").get_json() == []


def test_create_group_rejects_bad_input(client):
    assert client.post("/groups", json={
        "name": "X"}).status_code == 400
    assert client.post("/groups", json={
        "name": "X", "subject": "Y", "max_members": 0}).status_code == 400


def test_join_group_and_duplicate_rejected(client, group):
    gid = group["id"]
    r = client.post(f"/groups/{gid}/members", json={
        "name": "Usman", "email": "usman@example.com"})
    assert r.status_code == 201
    dup = client.post(f"/groups/{gid}/members", json={
        "name": "Usman 2", "email": "USMAN@example.com"})
    assert dup.status_code == 409
    assert "already a member" in dup.get_json()["error"]


def test_join_rejects_bad_email_and_full_group(client, group):
    gid = group["id"]
    assert client.post(f"/groups/{gid}/members", json={
        "name": "A", "email": "not-an-email"}).status_code == 400
    client.post(f"/groups/{gid}/members", json={
        "name": "A", "email": "a@example.com"})
    client.post(f"/groups/{gid}/members", json={
        "name": "B", "email": "b@example.com"})
    full = client.post(f"/groups/{gid}/members", json={
        "name": "C", "email": "c@example.com"})
    assert full.status_code == 409
    assert "full" in full.get_json()["error"]


def test_schedule_session(client, group):
    gid = group["id"]
    day = (date.today() + timedelta(days=2)).isoformat()
    r = client.post(f"/groups/{gid}/sessions", json={
        "topic": "Lexical Analysis", "date": day, "start_time": "18:00",
        "duration_minutes": 90})
    assert r.status_code == 201
    assert r.get_json()["duration_minutes"] == 90
    sessions = client.get(f"/groups/{gid}/sessions").get_json()
    assert len(sessions) == 1


def test_session_clash_and_bad_date_rejected(client, group):
    gid = group["id"]
    day = (date.today() + timedelta(days=2)).isoformat()
    payload = {"topic": "Parsing", "date": day, "start_time": "18:00"}
    assert client.post(f"/groups/{gid}/sessions", json=payload).status_code == 201
    clash = client.post(f"/groups/{gid}/sessions", json=payload)
    assert clash.status_code == 409
    bad = client.post(f"/groups/{gid}/sessions", json={
        "topic": "X", "date": "02/12/2026", "start_time": "18:00"})
    assert bad.status_code == 400
    bad_time = client.post(f"/groups/{gid}/sessions", json={
        "topic": "X", "date": day, "start_time": "6pm"})
    assert bad_time.status_code == 400


def test_missing_group_404s(client, group):
    assert client.get("/groups/999").status_code == 404
    assert client.post("/groups/999/members", json={
        "name": "A", "email": "a@example.com"}).status_code == 404
    assert client.post("/groups/999/sessions", json={
        "topic": "X", "date": "2026-12-02",
        "start_time": "18:00"}).status_code == 404


def test_leave_and_delete_group(client, group):
    gid = group["id"]
    member = client.post(f"/groups/{gid}/members", json={
        "name": "Usman", "email": "usman@example.com"}).get_json()
    assert client.delete(
        f"/groups/{gid}/members/{member['id']}").status_code == 200
    assert client.delete(
        f"/groups/{gid}/members/{member['id']}").status_code == 404
    assert client.delete(f"/groups/{gid}").status_code == 200
    assert client.get(f"/groups/{gid}").status_code == 404
