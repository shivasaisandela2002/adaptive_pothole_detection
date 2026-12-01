"""Alert routing and transmission.

* :meth:`AlertDispatcher.transmit` — event to the cloud: 4G (Flask ingest + Firebase) first,
  LoRa backup second, else queued in the outbox for a later retry.
* :meth:`AlertDispatcher.notify` — driver's mobile, GHMC ward, and police (CRITICAL only).
* :meth:`AlertDispatcher.driver_alert` — instant push when a pothole is first confirmed.

Every action is appended to ``results/alerts_outbox.jsonl`` with status
``sent`` / ``dry_run`` / ``failed``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from alerts.channels import CloudChannel, FirebaseChannel, LoraChannel, SmsChannel, env, gemini_report, load_env
from configs import load_config, project_path
from transmission.payload import OutboxQueue, PotholeEvent, channel_order, to_lora_bytes

CRITICAL = "CRITICAL"


@dataclass
class AlertResult:
    recipient: str
    channel: str
    status: str  # sent | dry_run | failed
    detail: str = ""


def describe(event: PotholeEvent) -> str:
    """One-line human summary used in SMS / push messages."""
    tag = " (estimated)" if event.estimated else ""
    return (
        f"{event.risk_level} pothole{tag} at {event.lat:.6f},{event.lon:.6f} ({event.ward_name}): "
        f"depth {event.depth_cm:.1f} cm, {event.length_cm:.0f}x{event.width_cm:.0f} cm, "
        f"area {event.area_cm2:.0f} cm2 [{event.vehicle_type}]"
    )


def ghmc_report(event: PotholeEvent) -> str:
    """Formal GHMC complaint: Gemini when GEMINI_API_KEY is set, otherwise a template."""
    est = "Measurements are camera-only ESTIMATES (no LiDAR)." if event.estimated else "Measured with LiDAR."
    prompt = (
        "You are an automated civic infrastructure analyst. Write a brief, formal 3-paragraph report to the "
        "GHMC requesting road maintenance.\n"
        f"Hazard: pothole, risk level {event.risk_level} (score {event.risk_score}) for {event.vehicle_type}.\n"
        f"Location: GPS {event.lat}, {event.lon}, ward {event.ward_name} ({event.ward_id}).\n"
        f"Size: depth {event.depth_cm} cm, length {event.length_cm} cm, width {event.width_cm} cm, "
        f"area {event.area_cm2} cm2, volume {event.volume_cm3} cm3. {est}\n"
        "Explain the danger to two-wheelers and four-wheelers and request repair. Keep it professional."
    )
    text = gemini_report(prompt)
    if text:
        return text
    return (
        f"To: GHMC {event.ward_name} ward ({event.ward_id})\n"
        f"Subject: {event.risk_level} risk pothole reported at {event.lat:.6f}, {event.lon:.6f}\n\n"
        f"An automated vehicle-mounted detection system recorded a pothole on {event.timestamp_utc} (UTC). "
        f"Depth {event.depth_cm:.1f} cm, size {event.length_cm:.0f} x {event.width_cm:.0f} cm, "
        f"area {event.area_cm2:.0f} cm2, volume {event.volume_cm3:.0f} cm3. {est}\n\n"
        f"The hazard is rated {event.risk_level} for {event.vehicle_type.replace('_', '-')} traffic. "
        "Two-wheelers are especially at risk of loss of control. Immediate inspection and repair are requested.\n\n"
        f"Reference: {event.event_id}"
    )


class AlertDispatcher:
    def __init__(self) -> None:
        load_env()
        self.cfg = load_config("alerts")
        self.cloud = CloudChannel()
        self.firebase = FirebaseChannel()
        self.lora = LoraChannel()
        self.sms = SmsChannel()
        self.queue = OutboxQueue()
        self.log_path = project_path(self.cfg["outbox_log"])

    # ---- logging -------------------------------------------------------------
    def _log(self, event: PotholeEvent, result: AlertResult, extra: dict[str, Any] | None = None) -> AlertResult:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "logged_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "event_id": event.event_id,
            "risk_level": event.risk_level,
            "estimated": event.estimated,
            **result.__dict__,
            **(extra or {}),
        }
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        return result

    def _run(self, event: PotholeEvent, recipient: str, channel: Any, action: Any, extra: dict | None = None) -> AlertResult:
        if not channel.configured:
            return self._log(event, AlertResult(recipient, channel.name, "dry_run", "channel not configured in .env"), extra)
        try:
            action()
            return self._log(event, AlertResult(recipient, channel.name, "sent"), extra)
        except Exception as exc:  # any channel failure is logged, never crashes the pipeline
            return self._log(event, AlertResult(recipient, channel.name, "failed", str(exc)[:300]), extra)

    # ---- transmission (4G main, LoRa backup) ----------------------------------
    def transmit(self, event: PotholeEvent) -> AlertResult:
        """Deliver the event to the cloud; returns the result of the channel that took it."""
        payload = event.to_dict()
        last: AlertResult | None = None
        for name in channel_order():
            if name == "4g":
                results = [
                    self._run(event, "cloud", self.cloud, lambda: self.cloud.send(payload)),
                    self._run(event, "cloud", self.firebase, lambda: self.firebase.send(payload)),
                ]
                if any(r.status == "sent" for r in results):
                    return next(r for r in results if r.status == "sent")
                if all(r.status == "dry_run" for r in results):
                    return results[0]
                last = results[-1]
            elif name == "lora":
                frame = to_lora_bytes(event)
                r = self._run(event, "cloud", self.lora, lambda: self.lora.send(frame), {"lora_bytes": len(frame)})
                if r.status == "sent":
                    return r
                last = r
        self.queue.push(event)
        return self._log(event, AlertResult("cloud", "queue", "failed", f"queued for retry ({last.detail if last else ''})"))

    def retry_queued(self) -> list[AlertResult]:
        """Re-send events that previously failed on every channel."""
        return [self.transmit(e) for e in self.queue.drain()]

    # ---- notifications ------------------------------------------------------
    def recipients(self, level: str) -> list[str]:
        """Who is notified at this level; police is hard-limited to CRITICAL."""
        out = [r for r, levels in self.cfg["routing"].items() if level in levels]
        if level != CRITICAL and "police" in out:
            out.remove("police")
        return out

    def driver_alert(self, event: PotholeEvent) -> list[AlertResult]:
        if "driver" not in self.recipients(event.risk_level):
            return []
        text = describe(event)
        results = [
            self._run(
                event, "driver", self.firebase,
                lambda: self.firebase.push_driver("Pothole ahead", text, {"event_id": event.event_id, "level": event.risk_level}),
            )
        ]
        phone = env("DRIVER_PHONE")
        if phone:
            results.append(self._run(event, "driver", self.sms, lambda: self.sms.send(phone, text)))
        return results

    def notify(self, event: PotholeEvent, include_driver: bool = True) -> list[AlertResult]:
        results: list[AlertResult] = []
        who = self.recipients(event.risk_level)
        if include_driver and "driver" in who:
            results += self.driver_alert(event)
        if "ghmc_ward" in who:
            report = ghmc_report(event)
            phone = env("GHMC_WARD_PHONE")
            results.append(
                self._run(event, "ghmc_ward", self.sms, lambda: self.sms.send(phone, describe(event)), {"report": report})
                if phone
                else self._log(event, AlertResult("ghmc_ward", "dashboard", "sent", "listed on ward dashboard"), {"report": report})
            )
        if "police" in who and event.risk_level == CRITICAL:
            phone = env("POLICE_PHONE")
            text = "CRITICAL road hazard: " + describe(event)
            results.append(
                self._run(event, "police", self.sms, lambda: self.sms.send(phone, text))
                if phone
                else self._log(event, AlertResult("police", "sms", "dry_run", "POLICE_PHONE not set"))
            )
        return results
