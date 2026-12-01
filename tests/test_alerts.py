from __future__ import annotations

import json

import pytest
import requests

import alerts.channels as channels
from alerts.dispatcher import ghmc_report
from tests.test_transmission import make_event


class FakeResponse:
    def __init__(self, status: int = 201, body: dict | None = None) -> None:
        self.status_code = status
        self._body = body or {}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self) -> dict:
        return self._body


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(channels.time, "sleep", lambda s: None)


def log_rows(d) -> list[dict]:
    return [json.loads(x) for x in d.log_path.read_text().splitlines()]


def test_unconfigured_transmit_is_dry_run(isolated_dispatcher) -> None:
    r = isolated_dispatcher.transmit(make_event())
    assert r.status == "dry_run"
    assert len(isolated_dispatcher.queue) == 0
    assert all(row["status"] == "dry_run" for row in log_rows(isolated_dispatcher))


def test_4g_success(monkeypatch, isolated_dispatcher) -> None:
    sent: list = []
    monkeypatch.setattr(channels.requests, "post", lambda url, **kw: sent.append((url, kw)) or FakeResponse(201))
    isolated_dispatcher.cloud.base = "http://cloud.test"
    r = isolated_dispatcher.transmit(make_event())
    assert r.status == "sent" and r.channel == "cloud_4g"
    assert sent[0][0] == "http://cloud.test/api/potholes"
    assert sent[0][1]["json"]["estimated"] is True


def test_4g_down_falls_back_to_lora_then_queue(monkeypatch, isolated_dispatcher) -> None:
    def down(url, **kw):
        raise requests.ConnectionError("no network")

    monkeypatch.setattr(channels.requests, "post", down)
    isolated_dispatcher.cloud.base = "http://cloud.test"
    frames: list[bytes] = []
    isolated_dispatcher.lora.port = "COM9"
    monkeypatch.setattr(isolated_dispatcher.lora, "send", lambda frame: frames.append(frame))
    r = isolated_dispatcher.transmit(make_event())
    assert r.status == "sent" and r.channel == "lora" and len(frames[0]) <= 51

    isolated_dispatcher.lora.port = None  # LoRa unavailable too -> queued for retry
    r = isolated_dispatcher.transmit(make_event())
    assert r.channel == "queue" and len(isolated_dispatcher.queue) == 1


def test_retry_queued(monkeypatch, isolated_dispatcher) -> None:
    isolated_dispatcher.queue.push(make_event())
    results = isolated_dispatcher.retry_queued()
    assert len(results) == 1 and len(isolated_dispatcher.queue) == 0


def test_police_only_for_critical(isolated_dispatcher) -> None:
    assert "police" not in isolated_dispatcher.recipients("HIGH")
    assert "police" in isolated_dispatcher.recipients("CRITICAL")
    isolated_dispatcher.cfg["routing"]["police"] = ["HIGH", "CRITICAL"]  # misconfigured
    assert "police" not in isolated_dispatcher.recipients("HIGH")       # still blocked in code


def test_notify_routes_by_level(monkeypatch, isolated_dispatcher) -> None:
    monkeypatch.setenv("POLICE_PHONE", "+910000000000")
    isolated_dispatcher.notify(make_event("CRITICAL"))
    who = {row["recipient"] for row in log_rows(isolated_dispatcher)}
    assert {"driver", "ghmc_ward", "police"} <= who

    isolated_dispatcher.log_path.unlink()
    isolated_dispatcher.notify(make_event("LOW"))
    who = {row["recipient"] for row in log_rows(isolated_dispatcher)}
    assert who == {"ghmc_ward"}


def test_sms_uses_twilio_form_post(monkeypatch, isolated_dispatcher) -> None:
    calls: list = []
    monkeypatch.setattr(channels.requests, "post", lambda url, **kw: calls.append((url, kw)) or FakeResponse(201))
    monkeypatch.setenv("POLICE_PHONE", "+910000000000")
    sms = isolated_dispatcher.sms
    sms.sid, sms.token, sms.sender = "AC123", "tok", "+15550000000"
    isolated_dispatcher.notify(make_event("CRITICAL"), include_driver=False)
    url, kw = next(c for c in calls if "twilio" in c[0])
    assert "AC123" in url and kw["data"]["To"] == "+910000000000" and "estimated" in kw["data"]["Body"]


def test_ghmc_report_template_without_key() -> None:
    text = ghmc_report(make_event("HIGH", estimated=True))
    assert "GHMC" in text and "ESTIMATES" in text


def test_ghmc_report_uses_gemini_when_key(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    body = {"candidates": [{"content": {"parts": [{"text": "Formal report"}]}}]}
    seen: dict = {}

    def fake_post(url, **kw):
        seen.update(kw)
        return FakeResponse(200, body)

    monkeypatch.setattr(channels.requests, "post", fake_post)
    assert ghmc_report(make_event()) == "Formal report"
    assert seen["headers"]["x-goog-api-key"] == "test-key"  # key in header, never in the URL
