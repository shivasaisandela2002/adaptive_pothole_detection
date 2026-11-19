# M.Tech Major Project — Road Hazard Detection & Alerting

A Python pipeline that detects road hazards with YOLO26 (Ultralytics), fuses LiDAR point clouds (Open3D),
scores risk, tags events with GPS location (NMEA over serial), sends alerts (Firebase / SMS), and shows
them on a Flask + Folium map dashboard.

## Layout
| Folder | Purpose |
|---|---|
| `detection/` | YOLO26 object/hazard detection |
| `lidar/` | LiDAR point-cloud processing (Open3D) |
| `risk/` | Risk scoring from detections + depth |
| `location/` | GPS parsing (pynmea2, pyserial) |
| `alerts/` | Firebase and SMS notifications |
| `dashboard/` | Flask + Folium map dashboard |
| `configs/` | YAML configs |
| `data/` | Datasets (`data/raw/` is git-ignored) |
| `models/` | Model weights (`*.pt` is git-ignored) |
| `results/` | Evaluation results |
| `tests/` | pytest tests |

## Setup (Windows, Python 3.11)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env   # then fill in real keys
```

## Tests
```powershell
pytest
```
