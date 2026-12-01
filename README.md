# Pothole Detection & Risk Alerts for Two- and Four-Wheelers (YOLO26n + LiDAR)

M.Tech major project. It upgrades the earlier
[YOLO11n pothole reporter](https://github.com/shivasaisandela2002/Pothole-detection-using-the-deeplearing-and-YOLOV11n)
(one photo → Streamlit → Gemini report) into a **vehicle-mounted video analytics system**:

- **YOLO26n** detector, fine-tuned on the same 6,035-image Roboflow pothole dataset. The old YOLO11n
  weights are kept as a fallback and as an accuracy/speed baseline.
- **Video, photo and live webcam** input. Video gets frame-to-frame tracking, so each physical pothole
  gets one ID.
- **Measurement** of depth (cm), length × width (cm), area (cm²) and volume. Measurements come from
  LiDAR–camera fusion when LiDAR is present, otherwise from camera-only geometry, labelled **estimated**.
- **Risk** rated LOW / MEDIUM / HIGH / CRITICAL per vehicle type (two-wheelers weigh depth more), plus a
  **live driver warning** overlaid on the video based on time-to-reach.
- **GPS tagging** from an NMEA serial module, a recorded NMEA log, photo EXIF, or manual entry.
  Each pothole is mapped to its GHMC ward.
- **Transmission** over 4G (main) with LoRa as backup, and an offline queue if both fail.
- **Alerts**: the driver's mobile, the GHMC ward, and the police (**CRITICAL only**).
- **Cloud dashboard** (Flask + Folium): upload and analyze, a live pothole map, a GHMC ward dashboard
  with repair status, and an ingest API.

## Pipeline

```
camera (video / photo / webcam) ─► YOLO26n ─► LiDAR–camera fusion ─► measurement ─► tracking
   capture/                        detection/  lidar/ + fusion/          measurement/   tracking/
                                                 (photos: none → camera-only, "estimated")
─► risk (LOW…CRITICAL, per vehicle) ─► GPS + ward ─► payload (JSON / 28-byte LoRa) ─► 4G │ LoRa │ queue
   risk/                               location/     transmission/                       alerts/
─► driver push · GHMC ward · police (CRITICAL) ─► cloud store ─► live map + ward dashboard
   alerts/                                         dashboard/
```

`pipeline/run.py` wires the stages together. All tunables are in `configs/*.yaml`.

| Folder | Purpose |
|---|---|
| `capture/` | Frame source for video, photo and webcam; demo-video maker |
| `detection/` | YOLO26n detector, dataset import, training, evaluation, benchmark |
| `lidar/` | Point-cloud I/O (.pcd/.ply/.bin/.npy/.csv), crop, voxel, RANSAC road plane, time sync |
| `fusion/` | Camera model (FOV intrinsics, flat-road back-projection), LiDAR → image projection |
| `measurement/` | LiDAR measurement or camera-only estimate (`estimated=True`) |
| `tracking/` | IoU + centre-shift tracker; keeps the best measurement per pothole |
| `risk/` | Severity score → level per vehicle type; driver time-to-reach warning |
| `location/` | NMEA (serial / log), EXIF GPS, static fix, GHMC ward lookup |
| `transmission/` | Event schema, compact LoRa frame, offline outbox queue (no network I/O) |
| `alerts/` | **All** network I/O: Flask cloud (4G), Firebase, LoRa serial, Twilio SMS, Gemini report |
| `dashboard/` | Flask app: upload/analyze, Folium map, GHMC ward dashboard, ingest API |
| `pipeline/` | End-to-end orchestrator, video overlay, CLI |
| `configs/` | YAML configs + the single config loader |

## Setup (Windows, Python 3.11)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1          # cmd: .venv\Scripts\activate.bat · Git Bash: source .venv/Scripts/activate
pip install -r requirements.txt
copy .env.example .env              # optional: fill in keys (missing keys = dry-run alerts)
```

### Dataset and weights

```powershell
git clone https://github.com/shivasaisandela2002/Pothole-detection-using-the-deeplearing-and-YOLOV11n old_repo
python -m detection.prepare_dataset --src old_repo --legacy-weights
```

This copies the dataset to `data/raw/pothole/` and the old YOLO11n weights to
`models/pothole_yolo11n.pt`. Both are git-ignored.

## Train YOLO26n

**On this laptop (CPU, short run)** takes about 18 min per epoch, so 10 epochs at 512 px is about 3 hours:

```powershell
python -m detection.train --profile local
```

**On Google Colab (GPU, full run)** takes about 1–2 min per epoch. Use Runtime → GPU, then:

```python
!pip install -q -U "ultralytics>=8.4.0"
!git clone -q --depth 1 https://github.com/shivasaisandela2002/Pothole-detection-using-the-deeplearing-and-YOLOV11n ds
from ultralytics import YOLO
YOLO("yolo26n.pt").train(data="ds/data.yaml", epochs=100, imgsz=640, batch=32, patience=20, seed=42)
from google.colab import files; files.download("runs/detect/train/weights/best.pt")
```

Save the downloaded file as `models/pothole_yolo26n.pt`. The pipeline picks it up automatically
because it is first in `configs/detection.yaml`.

### Compare YOLO26n against YOLO11n

```powershell
python -m detection.evaluate --split test                       # P, R, F1, mAP50, mAP50-95 → results/metrics.json
python -m detection.benchmark --source data/demo/demo_drive.mp4 # FPS per model → results/benchmark.json/.png
```

## Run

```powershell
# video from a two-wheeler or four-wheeler dashcam
python -m pipeline.run --source ride.mp4 --vehicle two_wheeler
# with LiDAR scans (folder, 10 Hz, synced by time) and a recorded GPS log
python -m pipeline.run --source drive.mp4 --vehicle four_wheeler --lidar-dir scans/ --nmea drive.nmea
# live webcam + serial GPS, with a preview window (q to quit)
python -m pipeline.run --source 0 --vehicle two_wheeler --gps-serial --show
# a single photo (camera-only, estimated; GPS from EXIF if present)
python -m pipeline.run --source pothole.jpg --lat 17.4375 --lon 78.4482
# no dashcam footage yet? make a demo clip from the test photos
python -m capture.make_demo_video --images data/raw/pothole/test/images --out data/demo/demo_drive.mp4
```

Each run writes `results/runs/<timestamp>/` containing:
- `annotated.webm` (or `annotated.jpg` for a photo), with boxes coloured by risk and the warning banner
- `snapshots/` with one image per pothole
- `summary.json`

All alerts are logged to `results/alerts_outbox.jsonl`.

### Live ride with device GPS (phone or laptop)

Double-click `START_APP.bat`, answer **Y** to allow phones, and open **Live ride**.

- **Phone:** open the `https://<laptop-ip>:5443` address printed in the window (the phone must be on the same Wi-Fi).
  Accept the certificate warning once.
- **Allow access:** the browser asks for **camera** and **location**. Every pothole is then saved at the device's real GPS
  position, with its accuracy (±m).
- **While riding:** you get voice warnings, a moving route map, and alerts for known potholes ahead (within 100 m).
- **Analyze page:** it also asks for your location to tag uploads. A photo that already contains GPS keeps its own location.

### Dashboard

```powershell
python -m dashboard.app        # http://127.0.0.1:5000
```

- **`/`**: upload a photo or video and choose two-wheeler or four-wheeler.
- **`/map`**: live map. Marker colour shows risk; a dashed outline means estimated.
- **`/wards`**: GHMC ward dashboard, where you can set a pothole's repair status.
- **`POST /api/potholes`**: the endpoint vehicles send to over 4G. Set `CLOUD_INGEST_URL=http://127.0.0.1:5000`
  in `.env` to have the pipeline send to it.

## Tests

```powershell
pytest
```

There is one test file per module. The tests use synthetic LiDAR clouds with known pothole geometry,
exact camera projections, fake detectors and mocked HTTP. They never use the network or real secrets.

## Notes and limitations

- **Camera-only sizes are estimates.** They assume a flat road and the mounting height and pitch in
  `configs/camera.yaml`; depth is inferred from size. Calibrate `hfov_deg`, `height_m` and `pitch_deg`
  for your camera. Handheld photos are the least accurate.
- **LiDAR extrinsics:** `configs/lidar.yaml → lidar_to_camera` is a placeholder (axis swap only).
  Replace it with your calibration.
- **GHMC wards** in `configs/location.yaml` are placeholder centroids. Replace them with real ward data.
- **Video codec:** OpenCV's pip build on Windows has no working H.264 encoder, so output is VP8 `.webm`,
  which plays in browsers. Encoding costs some FPS. Set `write_video: false` in `configs/pipeline.yaml`
  for live use.
- **Security:** the old repo commits `.streamlit/secrets.toml` with a Gemini API key. Revoke that key
  and remove the file from the repo. Here, secrets live only in `.env`, which is git-ignored.
