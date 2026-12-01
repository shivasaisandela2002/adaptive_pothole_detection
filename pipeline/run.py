"""End-to-end pothole pipeline for video, photo, webcam and live browser frames.

capture -> detection -> (LiDAR fusion) -> measurement -> tracking -> risk -> GPS ->
transmission payload -> alerts, with a driver-warning HUD drawn on the output video.

* :class:`PipelineSession` processes one stream frame by frame (used by the live dashboard).
* :meth:`PotholePipeline.run` drives a session over a file / webcam source.

Usage:
    python -m pipeline.run --source road.mp4 --vehicle two_wheeler
    python -m pipeline.run --source pothole.jpg
    python -m pipeline.run --source 0 --vehicle four_wheeler --show       # webcam
    python -m pipeline.run --source drive.mp4 --lidar-dir scans/ --nmea drive.nmea
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from alerts.dispatcher import AlertDispatcher
from capture.source import Frame, FrameSource, SourceKind
from configs import load_config, project_path
from detection.detector import Detection, FrameDetector, PotholeDetector
from fusion.camera import CameraModel
from fusion.fuse import LidarCameraFusion
from lidar.pointcloud import LidarScan, LidarSequence
from location.gps import GeoFix, GpsProvider, NmeaLogGps, SerialGps, StaticGps, exif_gps, nearest_ward
from measurement.measure import Measurement, measure
from risk.scorer import RiskLevel, VehicleType, assess, driver_warning
from tracking.tracker import PotholeTracker, Track
from transmission.payload import PotholeEvent, build_event


def hex_to_bgr(value: str) -> tuple[int, int, int]:
    v = value.lstrip("#")
    r, g, b = (int(v[i : i + 2], 16) for i in (0, 2, 4))
    return (b, g, r)


@dataclass
class FrameResult:
    """What one processed frame produced."""

    annotated: np.ndarray | None
    tracks: list[dict[str, Any]]            # visible tracks: id, bbox, confirmed, level, label, color
    warning: tuple[RiskLevel, str] | None   # most urgent driver warning this frame
    new_events: list[PotholeEvent]          # potholes finalised this frame


@dataclass
class PipelineResult:
    run_dir: Path
    source_kind: str
    vehicle_type: str
    model: str
    frames: int
    processing_fps: float
    output_media: Path | None
    events: list[PotholeEvent] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        levels = [e.risk_level for e in self.events]
        return {
            "run_dir": str(self.run_dir),
            "source_kind": self.source_kind,
            "vehicle_type": self.vehicle_type,
            "model": self.model,
            "frames": self.frames,
            "processing_fps": round(self.processing_fps, 2),
            "output_media": str(self.output_media) if self.output_media else None,
            "potholes": len(self.events),
            "by_level": {lvl.value: levels.count(lvl.value) for lvl in RiskLevel},
            "events": [e.to_dict() for e in self.events],
        }


class PotholePipeline:
    """Holds the shared pieces (detector, vehicle, LiDAR, dispatcher, styling)."""

    def __init__(
        self,
        vehicle: VehicleType | str = VehicleType.FOUR_WHEELER,
        detector: FrameDetector | None = None,
        gps: GpsProvider | None = None,
        lidar: LidarSequence | None = None,
        dispatcher: Any | None = None,
        send_alerts: bool = True,
    ) -> None:
        self.vehicle = VehicleType(vehicle)
        self.detector = detector or PotholeDetector()
        self.gps = gps
        self.lidar = lidar
        self.dispatcher = dispatcher if dispatcher is not None else (AlertDispatcher() if send_alerts else None)
        self.cfg = load_config("pipeline")
        self.det_cfg = load_config("detection")
        self.colors_hex: dict[str, str] = load_config("risk")["colors_hex"]
        self.colors = {k: hex_to_bgr(v) for k, v in self.colors_hex.items()}
        self.hud = self.cfg["hud"]

    @property
    def model_name(self) -> str:
        return getattr(self.detector, "model_name", type(self.detector).__name__)

    def new_run_dir(self, prefix: str = "") -> Path:
        return project_path(self.cfg["runs_dir"]) / f"{prefix}{datetime.now().strftime('%Y%m%d-%H%M%S-%f')[:-3]}"

    def session(self, kind: SourceKind, frame_size: tuple[int, int], run_dir: Path | None = None) -> "PipelineSession":
        return PipelineSession(self, kind, frame_size, run_dir or self.new_run_dir())

    # ---- whole-source run -------------------------------------------------------
    def run(
        self,
        source: str | int | Path,
        run_dir: Path | None = None,
        max_frames: int | None = None,
        show: bool = False,
        progress: Callable[[int, int | None], None] | None = None,
    ) -> PipelineResult:
        src = FrameSource(source, max_frames=max_frames)
        photo = src.kind is SourceKind.PHOTO
        run_dir = run_dir or self.new_run_dir()
        gps = self.gps or self._default_gps(source, photo)
        session: PipelineSession | None = None
        writer: cv2.VideoWriter | None = None
        output: Path | None = None
        t_start = time.perf_counter()

        for frame in src:
            if session is None:
                session = self.session(src.kind, frame.size, run_dir)
                if not photo and self.cfg["write_video"]:
                    writer, output = self._open_writer(run_dir, src.fps, frame.size)
            result = session.step(frame, gps.fix_at(frame.timestamp_s))
            if writer is not None:
                writer.write(result.annotated)
            if photo:
                output = run_dir / "annotated.jpg"
                cv2.imencode(".jpg", result.annotated)[1].tofile(str(output))
            if show:
                cv2.imshow("Pothole detection", result.annotated)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
            if progress is not None:
                progress(session.frames, src.frame_count)

        frames = 0
        events: list[PotholeEvent] = []
        if session is not None:
            session.close()
            frames, events = session.frames, session.events
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()
        elapsed = max(time.perf_counter() - t_start, 1e-9)
        result = PipelineResult(run_dir, src.kind.value, self.vehicle.value, self.model_name, frames,
                                frames / elapsed, output, events)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "summary.json").write_text(json.dumps(result.summary(), indent=2), encoding="utf-8")
        return result

    @staticmethod
    def _default_gps(source: str | int | Path, photo: bool) -> GpsProvider:
        if photo:
            fix = exif_gps(source)
            if fix is not None:
                return StaticGps(fix.lat, fix.lon, "exif")
        return StaticGps(source="default")

    def _open_writer(self, run_dir: Path, fps: float, size: tuple[int, int]) -> tuple[cv2.VideoWriter | None, Path | None]:
        for codec in self.cfg["video_codecs"]:
            path = run_dir / f"annotated{codec['ext']}"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec["fourcc"]), fps, size)
            if writer.isOpened():
                return writer, path
            writer.release()
        return None, None


class PipelineSession:
    """Stateful processing of one stream; feed frames with :meth:`step`, end with :meth:`close`."""

    def __init__(self, pipe: PotholePipeline, kind: SourceKind, frame_size: tuple[int, int], run_dir: Path) -> None:
        self.pipe = pipe
        self.kind = kind
        self.photo = kind is SourceKind.PHOTO
        self.run_dir = run_dir
        (run_dir / "snapshots").mkdir(parents=True, exist_ok=True)
        self.mount = "photo" if self.photo else pipe.vehicle.value
        self.camera = CameraModel.from_config(self.mount, *frame_size)
        self.tracker = PotholeTracker(frame_size, min_hits=1 if self.photo else None)
        self.lidar = None if self.photo else pipe.lidar  # photos never have LiDAR (camera-only, estimated)
        self.every_n = 1 if self.photo else max(1, int(pipe.det_cfg["detect_every_n_frames"]))
        self.frames = 0
        self.events: list[PotholeEvent] = []

    def step(self, frame: Frame, fix: GeoFix, draw: bool = True) -> FrameResult:
        self.frames += 1
        if frame.size != (self.camera.width, self.camera.height):  # live streams may change resolution
            self.camera = CameraModel.from_config(self.mount, *frame.size)
        current: dict[int, Measurement | None] = {}
        new_events: list[PotholeEvent] = []

        if frame.index % self.every_n == 0:
            dets = [d for d in self.pipe.detector.detect(frame.image) if self.photo or self._on_road(d)]
            scan = self.lidar.scan_at(frame.timestamp_s) if self.lidar is not None and dets else None
            fusion = LidarCameraFusion(self.camera, scan.points) if scan is not None else None
            matched, confirmed = self.tracker.update(dets, frame.index)
            for track, det in matched:
                m = self._measure(det, fusion, scan)
                current[track.track_id] = m
                if track.offer(m, frame.index):
                    track.extra.update(best_ts=frame.timestamp_s, best_fix=fix, best_det=det)
                    if self.pipe.cfg["save_track_snapshots"]:
                        track.extra["best_image"] = frame.image.copy()
                if track.best is not None:
                    track.extra["risk"] = assess(track.best, self.pipe.vehicle)
            if not self.photo:  # live driver push only makes sense while driving
                for track in confirmed:
                    self._on_confirmed(track)
            for track in self.tracker.pop_finished():
                new_events += self._finalize(track)

        warnings: list[tuple[RiskLevel, str]] = []
        for track in [] if self.photo else self.tracker.tracks:  # no driving context for a photo
            risk = track.extra.get("risk")
            m = current.get(track.track_id)
            if track.confirmed and risk is not None and m is not None:
                w = driver_warning(risk, m.distance_m, fix.speed_kmh)
                if w is not None:
                    warnings.append((w.level, w.message))
        warning = max(warnings, key=lambda x: x[0].rank) if warnings else None
        tracks = self._track_states(current)
        annotated = self._draw(frame, tracks, warning, fix) if draw else None
        return FrameResult(annotated, tracks, warning, new_events)

    def close(self) -> list[PotholeEvent]:
        """End of stream: finalise every remaining confirmed pothole."""
        new: list[PotholeEvent] = []
        for track in self.tracker.flush():
            new += self._finalize(track)
        return new

    # ---- stages -----------------------------------------------------------------
    def _on_road(self, det: Detection) -> bool:
        """Drop boxes whose bottom edge is above the horizon (sky / buildings)."""
        return self.camera.pixel_to_ground(det.center[0], det.y2) is not None

    def _measure(self, det: Detection, fusion: LidarCameraFusion | None, scan: LidarScan | None) -> Measurement | None:
        if fusion is not None and scan is not None:
            return measure(det, self.camera, fusion.points_in_box(det), scan.plane)
        return measure(det, self.camera)

    def _event_for(self, track: Track, snapshot: str | None = None) -> PotholeEvent | None:
        risk = track.extra.get("risk")
        if track.best is None or risk is None:
            return None
        fix: GeoFix = track.extra["best_fix"]
        event = build_event(
            lat=fix.lat,
            lon=fix.lon,
            ward=nearest_ward(fix.lat, fix.lon),
            risk=risk.to_dict(),
            measurement=track.best.to_dict(),
            confidence=track.max_confidence,
            source=self.kind.value,
            track_id=track.track_id,
            snapshot=snapshot,
            location_source=fix.source,
            gps_accuracy_m=fix.accuracy_m,
        )
        if "event_id" in track.extra:  # keep one id per pothole across driver alert and final report
            event.event_id = track.extra["event_id"]
        track.extra["event_id"] = event.event_id
        return event

    def _on_confirmed(self, track: Track) -> None:
        event = self._event_for(track)
        if event is not None and self.pipe.dispatcher is not None:
            self.pipe.dispatcher.driver_alert(event)

    def _finalize(self, track: Track) -> list[PotholeEvent]:
        snapshot = None
        image = track.extra.pop("best_image", None)
        if image is not None and track.best is not None:
            path = self.run_dir / "snapshots" / f"pothole_{track.track_id:03d}.jpg"
            level = track.extra["risk"].level.value if "risk" in track.extra else RiskLevel.LOW.value
            self._box(image, track.extra.get("best_det", track.detection).bbox, self.pipe.colors[level], f"#{track.track_id} {level}")
            cv2.imencode(".jpg", image)[1].tofile(str(path))
            snapshot = str(path)
        event = self._event_for(track, snapshot)
        if event is None:
            return []
        if self.pipe.dispatcher is not None:
            self.pipe.dispatcher.transmit(event)
            self.pipe.dispatcher.notify(event, include_driver=False)
        self.events.append(event)
        return [event]

    # ---- presentation -----------------------------------------------------------
    def _track_states(self, current: dict[int, Measurement | None]) -> list[dict[str, Any]]:
        states = []
        for t in self.tracker.tracks:
            if t.missed > 0:
                continue
            risk = t.extra.get("risk")
            if t.confirmed and risk is not None:
                m = current.get(t.track_id) or t.best
                est = " est" if risk.estimated else ""
                dist = f" {m.distance_m:.0f}m" if m is not None and m.distance_m is not None else ""
                depth = f" {t.best.depth_cm:.0f}cm" if t.best is not None else ""
                level = risk.level.value
                label, color = f"#{t.track_id} {level}{depth}{dist}{est}", self.pipe.colors_hex[level]
            else:
                level, label, color = None, f"{t.detection.confidence:.2f}", self.pipe.hud["unconfirmed_color_hex"]
            states.append({
                "id": t.track_id,
                "bbox": [round(v, 1) for v in t.detection.bbox],
                "confirmed": t.confirmed,
                "level": level,
                "label": label,
                "color": color,
            })
        return states

    def _box(self, img: np.ndarray, bbox: tuple[float, ...] | list[float], color: tuple[int, int, int], label: str) -> None:
        hud = self.pipe.hud
        x1, y1, x2, y2 = (int(round(v)) for v in bbox)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, hud["box_thickness"])
        scale = hud["font_scale"] * 0.7
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        top = y1 - th - 8
        if top < hud["banner_height_px"]:  # keep labels clear of the warning banner
            top = max(y1, hud["banner_height_px"])
        cv2.rectangle(img, (x1, top), (x1 + tw + 6, top + th + 8), color, -1)
        cv2.putText(img, label, (x1 + 3, top + th + 3), cv2.FONT_HERSHEY_SIMPLEX, scale, hex_to_bgr(hud["text_color_hex"]), 1, cv2.LINE_AA)

    def _draw(self, frame: Frame, tracks: list[dict[str, Any]], warning: tuple[RiskLevel, str] | None, fix: GeoFix) -> np.ndarray:
        hud = self.pipe.hud
        img = frame.image.copy()
        for t in tracks:
            self._box(img, t["bbox"], hex_to_bgr(t["color"]), t["label"])
        h, w = img.shape[:2]
        bh = hud["banner_height_px"]
        if warning is not None:
            level, msg = warning
            overlay = img.copy()
            cv2.rectangle(overlay, (0, 0), (w, bh), self.pipe.colors[level.value], -1)
            cv2.addWeighted(overlay, hud["banner_alpha"], img, 1 - hud["banner_alpha"], 0, img)
            cv2.putText(img, msg, (12, int(bh * 0.68)), cv2.FONT_HERSHEY_SIMPLEX, hud["font_scale"],
                        hex_to_bgr(hud["text_color_hex"]), 2, cv2.LINE_AA)
        speed = f"{fix.speed_kmh:.0f} km/h" if fix.speed_kmh is not None else "speed n/a"
        footer = f"{self.pipe.model_name} | {self.pipe.vehicle.value} | {fix.lat:.5f},{fix.lon:.5f} ({fix.source}) | {speed}"
        cv2.putText(img, footer, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, hud["font_scale"] * 0.6,
                    hex_to_bgr(hud["text_color_hex"]), 1, cv2.LINE_AA)
        return img


def build_gps(args: argparse.Namespace) -> GpsProvider | None:
    if args.nmea:
        return NmeaLogGps(args.nmea)
    if args.gps_serial:
        return SerialGps()
    if args.lat is not None and args.lon is not None:
        return StaticGps(args.lat, args.lon, "manual")
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="video file, photo, or webcam index (e.g. 0)")
    parser.add_argument("--vehicle", default="four_wheeler", choices=[v.value for v in VehicleType])
    parser.add_argument("--weights", default=None, help="override model weights")
    parser.add_argument("--lidar-dir", default=None, help="folder of LiDAR scans synced to the video")
    parser.add_argument("--nmea", default=None, help="recorded NMEA log synced to the video")
    parser.add_argument("--gps-serial", action="store_true", help="live GPS on SERIAL_PORT (.env)")
    parser.add_argument("--lat", type=float, default=None)
    parser.add_argument("--lon", type=float, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--no-alerts", action="store_true", help="do not transmit or notify")
    parser.add_argument("--show", action="store_true", help="show a live window (q / Esc to quit)")
    args = parser.parse_args()

    from alerts.channels import load_env
    from tqdm import tqdm

    load_env()
    pipe = PotholePipeline(
        vehicle=args.vehicle,
        detector=PotholeDetector(args.weights),
        gps=build_gps(args),
        lidar=LidarSequence(args.lidar_dir) if args.lidar_dir else None,
        send_alerts=not args.no_alerts,
    )
    bar = tqdm(unit="frame")

    def progress(done: int, total: int | None) -> None:
        bar.total = total
        bar.update(done - bar.n)

    result = pipe.run(args.source, max_frames=args.max_frames, show=args.show, progress=progress)
    bar.close()
    s = result.summary()
    print(json.dumps({k: v for k, v in s.items() if k != "events"}, indent=2))
    for e in result.events:
        tag = " (estimated)" if e.estimated else ""
        print(f"  #{e.track_id}: {e.risk_level}{tag} depth {e.depth_cm:.1f} cm, {e.length_cm:.0f}x{e.width_cm:.0f} cm, "
              f"area {e.area_cm2:.0f} cm2 @ {e.lat:.5f},{e.lon:.5f} [{e.ward_name}]")


if __name__ == "__main__":
    main()
