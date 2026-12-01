"""Outbound channels. ALL network / radio I/O of the project lives in ``alerts/``.

Every channel reads its secrets from ``.env`` only. A channel whose secrets are missing
is "unconfigured" and the dispatcher logs a dry-run instead of sending.
"""
from __future__ import annotations

import os
import time
from typing import Any

import requests
from dotenv import load_dotenv

from configs import PROJECT_ROOT, load_config


def load_env() -> None:
    """Load ``.env`` from the project root (idempotent; real env vars win)."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)


def env(name: str) -> str | None:
    value = os.getenv(name, "").strip()
    return value or None


def post_json(url: str, payload: dict[str, Any], headers: dict[str, str] | None = None, auth: Any = None,
              form: bool = False) -> requests.Response:
    """POST with retries and exponential backoff on connection errors / 429 / 5xx."""
    cfg = load_config("alerts")["http"]
    delay = cfg["backoff_s"]
    last_exc: Exception | None = None
    for attempt in range(cfg["retries"]):
        try:
            kwargs: dict[str, Any] = {"headers": headers, "auth": auth, "timeout": cfg["timeout_s"]}
            resp = requests.post(url, data=payload, **kwargs) if form else requests.post(url, json=payload, **kwargs)
            if resp.status_code == 429 or resp.status_code >= 500:
                last_exc = requests.HTTPError(f"HTTP {resp.status_code}", response=resp)
            else:
                resp.raise_for_status()
                return resp
        except (requests.ConnectionError, requests.Timeout) as exc:
            last_exc = exc
        if attempt < cfg["retries"] - 1:
            time.sleep(delay)
            delay *= 2
    raise ConnectionError(f"POST {url} failed after {cfg['retries']} attempts: {last_exc}")


class CloudChannel:
    """4G main link: POST the event JSON to the Flask cloud ingest endpoint."""

    name = "cloud_4g"

    def __init__(self) -> None:
        self.base = env("CLOUD_INGEST_URL")

    @property
    def configured(self) -> bool:
        return self.base is not None

    def send(self, payload: dict[str, Any]) -> None:
        path = load_config("alerts")["cloud_ingest_path"]
        post_json(self.base.rstrip("/") + path, payload)  # type: ignore[union-attr]


class FirebaseChannel:
    """Firebase Realtime Database (pothole records) + FCM push to the drivers' topic."""

    name = "firebase"
    _app: Any = None

    def __init__(self) -> None:
        self.cred_path = env("FIREBASE_CREDENTIALS_PATH")
        self.db_url = env("FIREBASE_DATABASE_URL")

    @property
    def configured(self) -> bool:
        return bool(self.cred_path and self.db_url and os.path.isfile(self.cred_path))

    def _ensure_app(self) -> None:
        if FirebaseChannel._app is None:
            import firebase_admin
            from firebase_admin import credentials

            FirebaseChannel._app = firebase_admin.initialize_app(
                credentials.Certificate(self.cred_path), {"databaseURL": self.db_url}
            )

    def send(self, payload: dict[str, Any]) -> None:
        from firebase_admin import db

        self._ensure_app()
        db.reference(load_config("alerts")["firebase"]["potholes_path"]).child(payload["event_id"]).set(payload)

    def push_driver(self, title: str, body: str, data: dict[str, str]) -> None:
        from firebase_admin import messaging

        self._ensure_app()
        topic = load_config("alerts")["firebase"]["driver_topic"]
        messaging.send(messaging.Message(topic=topic, notification=messaging.Notification(title, body), data=data))


class SmsChannel:
    """SMS via the Twilio REST API (plain HTTPS, no SDK)."""

    name = "sms"

    def __init__(self) -> None:
        self.sid = env("SMS_ACCOUNT_SID")
        self.token = env("SMS_AUTH_TOKEN")
        self.sender = env("SMS_FROM_NUMBER")

    @property
    def configured(self) -> bool:
        return bool(self.sid and self.token and self.sender and (env("SMS_PROVIDER") or "twilio") == "twilio")

    def send(self, to: str, body: str) -> None:
        url = f"https://api.twilio.com/2010-04-01/Accounts/{self.sid}/Messages.json"
        post_json(url, {"From": self.sender, "To": to, "Body": body}, auth=(self.sid, self.token), form=True)


class LoraChannel:
    """LoRa backup link: write the compact frame to a serial LoRa module as an AT command."""

    name = "lora"

    def __init__(self) -> None:
        self.port = env("LORA_SERIAL_PORT")

    @property
    def configured(self) -> bool:
        return self.port is not None

    def send(self, frame: bytes) -> None:
        import serial

        cfg = load_config("alerts")["lora_serial"]
        with serial.Serial(self.port, cfg["baudrate"], timeout=load_config("alerts")["http"]["timeout_s"]) as conn:
            conn.write(f"{cfg['command_prefix']}{frame.hex().upper()}\r\n".encode("ascii"))


def gemini_report(prompt: str) -> str | None:
    """Generate text with Gemini (REST). None if no key or the call fails."""
    key = env("GEMINI_API_KEY")
    cfg = load_config("alerts")["report"]
    if not key or not cfg["use_gemini_if_key"]:
        return None
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{cfg['gemini_model']}:generateContent"
    try:
        resp = post_json(url, {"contents": [{"parts": [{"text": prompt}]}]}, headers={"x-goog-api-key": key})
        return resp.json()["candidates"][0]["content"]["parts"][0]["text"]
    except (ConnectionError, requests.HTTPError, KeyError, IndexError, ValueError):
        return None
