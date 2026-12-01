# CLAUDE.md

## Project
Camera + LiDAR pothole detection with risk analysis and alerts, built from scratch (M.Tech major project).
Potholes are detected in camera frames, measured with fused LiDAR depth, tracked, scored for risk,
GPS-tagged, transmitted to the cloud, and pushed as alerts and onto a live pothole map.

## Pipeline (stage → folder)
1. Camera input: video / photo / webcam → `capture/`
2. Pothole detection with YOLO26n (Ultralytics) → `detection/`
3. LiDAR point-cloud I/O and preprocessing → `lidar/`
4. LiDAR–camera fusion (calibration, projection) → `fusion/`
5. Measurement: depth (cm), length × width (cm), area (cm²), volume → `measurement/`
6. Tracking across frames (one ID per pothole) → `tracking/`
7. Risk analysis: LOW / MEDIUM / HIGH / CRITICAL → `risk/`
8. GPS tagging (NMEA over serial) → `location/`
9. Transmission payloads: build, serialise, queue; choose 4G (main) or LoRa (backup) → `transmission/`
10. Cloud + alerts: Firebase / Flask uploads, driver's mobile, GHMC ward dashboard, police (CRITICAL only) → `alerts/`
11. Live pothole map (Flask + Folium) → `dashboard/`

`pipeline/run.py` orchestrates the stages (it holds no stage logic of its own). `configs/__init__.py`
is the single config loader (`load_config`, `project_path`). Model weights resolve via
`configs/detection.yaml` (YOLO26n first, legacy YOLO11n fallback).

## Rules
- Python 3.11. Type hints on every public function and class.
- One module per folder. Each pipeline stage stays in its own folder; don't mix stages.
- Every module has pytest tests in `tests/test_<module>.py`.
- Every threshold and weight lives in `configs/*.yaml` (e.g. `configs/risk.yaml`, `configs/measurement.yaml`)
  and is loaded through a single config loader. Never hard-code magic numbers.
- Photo-only input has no LiDAR: use camera-only severity and set `estimated=True`. The "estimated" label
  must carry through to transmission, alerts and the dashboard.
- Police are alerted for CRITICAL risk only.
- Network calls happen only inside `alerts/`, including 4G, LoRa, Firebase, SMS and Flask uploads.
  `transmission/` prepares payloads but never sends them.
- Secrets come only from `.env` (via python-dotenv). Never put them in code or YAML. `.env.example` lists the keys.
- Never commit model weights (`models/*.pt`), videos (`*.mp4`) or `.env`.

## Commands (Windows)
```powershell
.venv\Scripts\Activate.ps1          # activate venv (cmd: .venv\Scripts\activate.bat)
pip install -r requirements.txt     # install deps
pytest                              # run tests
python -m detection.train --profile local          # train YOLO26n (CPU); --profile full on GPU
python -m pipeline.run --source X.mp4 --vehicle two_wheeler   # photo / video / webcam index
python -m dashboard.app                            # dashboard at http://127.0.0.1:5000
```
