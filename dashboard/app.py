"""Cloud dashboard (Flask + Folium).

* ``/``                      upload a photo or video (asks for the device location), run the pipeline
* ``/live``                  live ride mode: phone/laptop camera + device GPS, real-time detection
* ``/jobs/<id>``             job progress, annotated media, detected potholes
* ``/map``                   live pothole map (colour = risk, "estimated" flagged)
* ``/wards``, ``/ward/<id>`` GHMC ward dashboard with repair status
* ``POST /api/potholes``     ingest endpoint used by vehicles over 4G
* ``GET  /api/potholes``     all potholes as JSON
* ``POST /api/live/{start,frame,stop}``  live ride session API

Run:  python -m dashboard.app          (laptop:  http://127.0.0.1:5000)
      python -m dashboard.app --lan    (also phones on the same Wi-Fi via https://<laptop-ip>:5443)
"""
from __future__ import annotations

import argparse
import json
import socket
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import folium
import numpy as np
from flask import Flask, abort, jsonify, redirect, render_template_string, request, send_from_directory, url_for
from werkzeug.utils import secure_filename

from capture.source import Frame, SourceKind
from configs import PROJECT_ROOT, load_config, project_path
from dashboard.store import STATUSES, PotholeStore
from location.gps import GeoFix, GpsProvider, StaticGps, exif_gps
from risk.scorer import RiskLevel, VehicleType

RESULTS_DIR = PROJECT_ROOT / "results"
DEVICE_SOURCES = ("device", "manual")


@dataclass
class Job:
    job_id: str
    filename: str
    vehicle: str
    status: str = "queued"  # queued | running | done | failed
    progress: str = ""
    summary: dict[str, Any] = field(default_factory=dict)
    error: str = ""


@dataclass
class LiveSession:
    session_id: str
    pipe: Any
    session: Any = None
    frames: int = 0
    potholes: int = 0
    last_seen: float = field(default_factory=time.monotonic)
    lock: threading.Lock = field(default_factory=threading.Lock)


class AsyncDispatcher:
    """Runs alert/transmission calls on a background thread so live frames stay fast."""

    def __init__(self, dispatcher: Any, executor: ThreadPoolExecutor) -> None:
        self.dispatcher, self.executor = dispatcher, executor

    def driver_alert(self, event: Any) -> None:
        self.executor.submit(self.dispatcher.driver_alert, event)

    def transmit(self, event: Any) -> None:
        self.executor.submit(self.dispatcher.transmit, event)

    def notify(self, event: Any, include_driver: bool = True) -> None:
        self.executor.submit(self.dispatcher.notify, event, include_driver)


def event_brief(e: Any) -> dict[str, Any]:
    d = e.to_dict() if hasattr(e, "to_dict") else dict(e)
    keys = ("event_id", "track_id", "lat", "lon", "risk_level", "estimated", "depth_cm", "length_cm", "width_cm",
            "area_cm2", "ward_name", "gps_accuracy_m", "location_source")
    return {k: d.get(k) for k in keys}


def location_text(r: dict[str, Any]) -> str:
    acc = r.get("gps_accuracy_m")
    src = {"device": "device GPS", "exif": "photo GPS", "nmea": "GPS module", "manual": "typed in",
           "default": "default (no GPS)"}.get(r.get("location_source", ""), r.get("location_source", "unknown"))
    return f"{src}{f' ±{acc:.0f} m' if acc is not None else ''}"


BASE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{{ title }}</title>
{% if refresh %}<meta http-equiv="refresh" content="2">{% endif %}{{ head|safe }}
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1d2330;--mute:#667085;--line:#e4e7ec;--acc:#2563eb;--ok:#15803d;--bad:#b91c1c}
@media (prefers-color-scheme:dark){:root{--bg:#0f1218;--card:#171b23;--ink:#e6e9ef;--mute:#98a2b3;--line:#2a303c;--acc:#60a5fa;--ok:#4ade80;--bad:#f87171}}
*{box-sizing:border-box}body{margin:0;font:15px/1.5 system-ui,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--ink)}
header{display:flex;gap:18px;align-items:center;padding:12px 16px;border-bottom:1px solid var(--line);background:var(--card);flex-wrap:wrap}
header b{font-size:17px}header a{color:var(--acc);text-decoration:none}main{max-width:1150px;margin:0 auto;padding:16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;margin-bottom:16px}
table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line)}
th{color:var(--mute);font-weight:600}.pill{display:inline-block;padding:1px 9px;border-radius:99px;color:#fff;font-size:12px;font-weight:700}
.LOW{background:#2ecc71}.MEDIUM{background:#d4ac0d}.HIGH{background:#e67e22}.CRITICAL{background:#e74c3c}
.est{color:#b45309;font-weight:600}.mute{color:var(--mute)}.ok{color:var(--ok)}.bad{color:var(--bad)}
input,select,button{font:inherit;padding:7px 10px;border-radius:7px;border:1px solid var(--line);background:var(--bg);color:var(--ink)}
button{background:var(--acc);color:#fff;border:0;cursor:pointer}button:disabled{opacity:.5;cursor:default}
button.alt{background:var(--bg);color:var(--ink);border:1px solid var(--line)}
.grid{display:flex;gap:12px;flex-wrap:wrap;align-items:end}
.stats{display:flex;gap:12px;flex-wrap:wrap}.stat{flex:1;min-width:120px}.stat b{font-size:24px;display:block}
video,img.media{max-width:100%;border-radius:8px}.snaps img{width:220px;max-width:100%;border-radius:6px;margin:4px}
.wrap{overflow-x:auto}
</style></head><body><header><b>Pothole Risk System</b><a href="/">Analyze</a><a href="/live">Live ride</a>
<a href="/map">Live map</a><a href="/wards">GHMC wards</a><a href="/api/potholes">API</a></header><main>{{ body|safe }}</main></body></html>"""

INDEX = """
<div class="card"><h2 style="margin-top:0">Analyze a photo or video</h2>
<form method="post" action="/analyze" enctype="multipart/form-data" class="grid">
<label>File<br><input type="file" name="file" required accept="image/*,video/*"></label>
<label>Vehicle<br><select name="vehicle">{% for v in vehicles %}<option value="{{v}}">{{ v.replace('_','-') }}</option>{% endfor %}</select></label>
<label>Latitude<br><input name="lat" id="lat" placeholder="17.3850" size="11"></label>
<label>Longitude<br><input name="lon" id="lon" placeholder="78.4867" size="11"></label>
<input type="hidden" name="accuracy" id="acc"><input type="hidden" name="loc_source" id="locsrc" value="manual">
<button type="button" class="alt" id="locbtn">📍 Use my location</button>
<button type="submit">Run detection</button></form>
<p id="locmsg" class="mute">Asking for your device location…</p>
<p class="mute">Photos that already contain GPS use their own location. Photos have no LiDAR, so their sizes are
camera-only and labelled <span class="est">estimated</span>. For real-time detection while riding, use <a href="/live">Live ride</a>.</p></div>
<div class="card stats">{% for lvl in levels %}<div class="stat"><span class="pill {{lvl}}">{{lvl}}</span><b>{{ counts[lvl] }}</b></div>{% endfor %}
<div class="stat"><span class="mute">total open</span><b>{{ open_count }}</b></div></div>
{% if jobs %}<div class="card wrap"><h3 style="margin-top:0">Recent jobs</h3><table><tr><th>File</th><th>Vehicle</th><th>Status</th><th>Potholes</th></tr>
{% for j in jobs %}<tr><td><a href="/jobs/{{j.job_id}}">{{ j.filename }}</a></td><td>{{ j.vehicle }}</td><td>{{ j.status }}</td>
<td>{{ j.summary.get('potholes','') }}</td></tr>{% endfor %}</table></div>{% endif %}
<script>
(function(){
  var CFG = {{ geo_json|safe }};
  var lat = document.getElementById('lat'), lon = document.getElementById('lon'), acc = document.getElementById('acc'),
      src = document.getElementById('locsrc'), msg = document.getElementById('locmsg');
  function say(text, cls){ msg.textContent = text; msg.className = cls || 'mute'; }
  function locate(){
    if (!window.isSecureContext) { say('Location needs https:// or localhost. Type the coordinates instead.', 'bad'); return; }
    if (!navigator.geolocation) { say('This browser cannot share location. Type the coordinates instead.', 'bad'); return; }
    say('Waiting for you to allow location access…');
    navigator.geolocation.getCurrentPosition(function(p){
      lat.value = p.coords.latitude.toFixed(6); lon.value = p.coords.longitude.toFixed(6);
      acc.value = p.coords.accuracy.toFixed(1); src.value = 'device';
      say('✔ Device location captured (accuracy ±' + Math.round(p.coords.accuracy) + ' m).', 'ok');
    }, function(e){
      say(e.code === 1 ? 'Location permission denied. Allow location for this site (lock icon in the address bar) or type the coordinates.'
                       : 'Could not get location: ' + e.message + '. Type the coordinates instead.', 'bad');
    }, {enableHighAccuracy: CFG.high_accuracy, timeout: CFG.timeout_ms, maximumAge: CFG.max_age_ms});
  }
  function manual(){ src.value = 'manual'; acc.value = ''; }
  lat.addEventListener('input', manual); lon.addEventListener('input', manual);
  document.getElementById('locbtn').onclick = locate;
  locate();
})();
</script>"""

LIVE_HEAD = """<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>.stage{position:relative;background:#000;border-radius:8px;overflow:hidden;min-height:120px}
.stage video{display:block;width:100%;border-radius:0}.stage canvas{position:absolute;inset:0;width:100%;height:100%}
.banner{padding:12px 14px;border-radius:8px;color:#fff;font-weight:700;font-size:18px;margin-bottom:10px}
#minimap{height:340px;border-radius:8px}</style>"""

LIVE = """
<div class="card"><h2 style="margin-top:0">Live ride mode</h2>
<p class="mute">Mount the phone (or point the laptop camera) at the road ahead. The app needs your <b>camera</b> to see potholes
and your <b>location</b> to put them on the map exactly where they are. Your browser will ask you to allow both.</p>
<div class="grid"><label>Vehicle<br><select id="vehicle">{% for v in vehicles %}<option value="{{v}}">{{ v.replace('_','-') }}</option>{% endfor %}</select></label>
<button id="start">▶ Allow camera &amp; location and start</button><button id="stop" class="alt" disabled>■ Stop</button>
<label><input type="checkbox" id="voice" checked> Voice warnings</label></div>
<p id="perm" class="mute">Not started.</p></div>
<div class="card"><div id="banner" class="banner" hidden></div>
<div class="stage"><video id="cam" playsinline muted></video><canvas id="overlay"></canvas></div>
<p id="stats" class="mute"></p></div>
<div class="card"><h3 style="margin-top:0">Your route and potholes</h3><div id="minimap"></div>
<div class="wrap"><table id="found"><tr><th>#</th><th>Risk</th><th>Depth cm</th><th>Size cm</th><th>Location</th></tr></table></div>
<p class="mute">Potholes are saved when they pass out of view (or when you press Stop). See them all on the <a href="/map">Live map</a>.</p></div>
<script>
(function(){
  var CFG = {{ cfg_json|safe }};
  var RANK = {LOW:0, MEDIUM:1, HIGH:2, CRITICAL:3};
  var $ = function(id){ return document.getElementById(id); };
  var video = $('cam'), overlay = $('overlay'), ctx = overlay.getContext('2d'), grab = document.createElement('canvas');
  var stream = null, watchId = null, running = false, session = null, pos = null, t0 = 0, lastSpoken = 0, found = 0;
  var warnedKnown = {};

  var map = L.map('minimap').setView([CFG.default_lat, CFG.default_lon], 15);
  L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {maxZoom: 19, attribution: '&copy; OpenStreetMap'}).addTo(map);
  var route = L.polyline([], {color: '#2563eb', weight: 4}).addTo(map), me = null, accCircle = null, centered = false;
  var known = [];
  fetch('/api/potholes').then(function(r){ return r.json(); }).then(function(rows){
    rows.filter(function(r){ return r.status !== 'repaired'; }).forEach(function(r){
      known.push(r);
      L.circleMarker([r.lat, r.lon], {radius: 6, color: CFG.colors[r.risk_level], dashArray: r.estimated ? '4' : null})
        .bindTooltip('Known ' + r.risk_level + ' pothole').addTo(map);
    });
  });

  function perm(text, cls){ $('perm').textContent = text; $('perm').className = cls || 'mute'; }
  function dist(a, b, c, d){
    var R = 6371000, p1 = a*Math.PI/180, p2 = c*Math.PI/180, dp = (c-a)*Math.PI/180, dl = (d-b)*Math.PI/180;
    var h = Math.sin(dp/2)*Math.sin(dp/2) + Math.cos(p1)*Math.cos(p2)*Math.sin(dl/2)*Math.sin(dl/2);
    return 2*R*Math.asin(Math.sqrt(h));
  }
  function speak(text, level){
    if (!$('voice').checked || !window.speechSynthesis) return;
    if (RANK[level] < RANK[CFG.voice_min_level]) return;
    var now = Date.now();
    if (now - lastSpoken < CFG.voice_cooldown_s * 1000) return;
    lastSpoken = now;
    speechSynthesis.speak(new SpeechSynthesisUtterance(text.replace('(est.)', '').replace(/\\(.*s\\)/, '')));
  }
  function banner(level, text){
    var b = $('banner');
    if (!text) { b.hidden = true; return; }
    b.hidden = false; b.style.background = CFG.colors[level]; b.textContent = text;
  }
  function onPos(p){
    pos = p;
    var ll = [p.coords.latitude, p.coords.longitude];
    route.addLatLng(ll);
    if (!me) { me = L.circleMarker(ll, {radius: 8, color: '#fff', weight: 3, fillColor: '#2563eb', fillOpacity: 1}).addTo(map);
               accCircle = L.circle(ll, {radius: p.coords.accuracy, color: '#2563eb', weight: 1, fillOpacity: .1}).addTo(map); }
    me.setLatLng(ll); accCircle.setLatLng(ll); accCircle.setRadius(p.coords.accuracy);
    if (!centered) { map.setView(ll, 17); centered = true; }
    var spd = p.coords.speed != null ? ' · ' + Math.round(p.coords.speed * 3.6) + ' km/h' : '';
    perm('📍 ' + ll[0].toFixed(6) + ', ' + ll[1].toFixed(6) + ' (±' + Math.round(p.coords.accuracy) + ' m)' + spd, 'ok');
    known.forEach(function(k){
      var d = dist(ll[0], ll[1], k.lat, k.lon);
      if (d <= CFG.known_pothole_alert_m && !warnedKnown[k.pothole_id]) {
        warnedKnown[k.pothole_id] = true;
        var msg = 'Known ' + k.risk_level + ' pothole ahead in ' + Math.round(d) + ' m';
        banner(k.risk_level, '⚠ ' + msg); speak(msg, k.risk_level);
      }
    });
  }
  function onPosError(e){
    perm(e.code === 1 ? 'Location permission denied — potholes will be saved at a default location. Allow location (lock icon in the address bar) for exact positions.'
                      : 'Location unavailable: ' + e.message, 'bad');
  }
  function draw(d, w, h){
    overlay.width = w; overlay.height = h; ctx.clearRect(0, 0, w, h);
    ctx.lineWidth = 3; ctx.font = 'bold 15px system-ui, sans-serif';
    d.tracks.forEach(function(t){
      var b = t.bbox; ctx.strokeStyle = t.color; ctx.strokeRect(b[0], b[1], b[2]-b[0], b[3]-b[1]);
      var tw = ctx.measureText(t.label).width + 8, ty = Math.max(0, b[1] - 20);
      ctx.fillStyle = t.color; ctx.fillRect(b[0], ty, tw, 20); ctx.fillStyle = '#fff'; ctx.fillText(t.label, b[0] + 4, ty + 15);
    });
    if (d.warning) { banner(d.warning.level, d.warning.message); speak(d.warning.message, d.warning.level); }
    else if (!$('banner').textContent.startsWith('⚠')) banner(null, null);
    addFound(d.new_potholes);
    $('stats').textContent = d.model + ' · ' + d.frame_ms + ' ms/frame · ' + d.frames + ' frames · ' + found + ' pothole(s) saved';
  }
  function addFound(list){
    (list || []).forEach(function(p){
      found += 1;
      L.circleMarker([p.lat, p.lon], {radius: 9, color: CFG.colors[p.risk_level], fillOpacity: .85, dashArray: p.estimated ? '4' : null})
        .bindPopup(p.risk_level + (p.estimated ? ' (estimated)' : '') + '<br>depth ' + p.depth_cm.toFixed(1) + ' cm').addTo(map);
      var row = $('found').insertRow(-1);
      row.innerHTML = '<td>' + p.track_id + '</td><td><span class="pill ' + p.risk_level + '">' + p.risk_level + '</span></td><td>' +
        p.depth_cm.toFixed(1) + (p.estimated ? ' <span class="est">est.</span>' : '') + '</td><td>' + Math.round(p.length_cm) + ' × ' +
        Math.round(p.width_cm) + '</td><td>' + p.lat.toFixed(6) + ', ' + p.lon.toFixed(6) +
        (p.gps_accuracy_m != null ? ' (±' + Math.round(p.gps_accuracy_m) + ' m)' : '') + '</td>';
    });
  }
  async function loop(){
    while (running) {
      if (!video.videoWidth) { await new Promise(function(r){ setTimeout(r, 100); }); continue; }
      var w = CFG.frame_width, h = Math.round(video.videoHeight * w / video.videoWidth);
      grab.width = w; grab.height = h; grab.getContext('2d').drawImage(video, 0, 0, w, h);
      var blob = await new Promise(function(r){ grab.toBlob(r, 'image/jpeg', CFG.jpeg_quality); });
      var fd = new FormData();
      fd.append('frame', blob, 'frame.jpg'); fd.append('session_id', session); fd.append('t', (performance.now() - t0) / 1000);
      if (pos) {
        fd.append('lat', pos.coords.latitude); fd.append('lon', pos.coords.longitude); fd.append('accuracy', pos.coords.accuracy);
        if (pos.coords.speed != null) fd.append('speed_kmh', pos.coords.speed * 3.6);
      }
      try {
        var res = await fetch('/api/live/frame', {method: 'POST', body: fd}), data = await res.json();
        if (!res.ok) throw new Error(data.error || res.status);
        draw(data, w, h);
      } catch (e) {
        $('stats').textContent = 'Connection problem: ' + e.message + ' — retrying…';
        await new Promise(function(r){ setTimeout(r, 1000); });
      }
    }
  }
  async function start(){
    if (!window.isSecureContext) { perm('Camera and location only work on https:// or localhost. On a phone, open the https:// address shown in the app window.', 'bad'); return; }
    $('start').disabled = true;
    perm('Waiting for you to allow location access…');
    if (navigator.geolocation) {
      var opts = {enableHighAccuracy: CFG.geo.high_accuracy, timeout: CFG.geo.timeout_ms, maximumAge: CFG.geo.max_age_ms};
      await new Promise(function(done){ navigator.geolocation.getCurrentPosition(function(p){ onPos(p); done(); }, function(e){ onPosError(e); done(); }, opts); });
      watchId = navigator.geolocation.watchPosition(onPos, onPosError, opts);
    } else { perm('This browser cannot share location.', 'bad'); }
    try {
      stream = await navigator.mediaDevices.getUserMedia({video: {facingMode: {ideal: 'environment'}, width: {ideal: 1280}}, audio: false});
    } catch (e) {
      perm('Camera permission denied or no camera: ' + e.message, 'bad'); $('start').disabled = false; return;
    }
    video.srcObject = stream; await video.play();
    var r = await fetch('/api/live/start', {method: 'POST', headers: {'Content-Type': 'application/json'},
                                             body: JSON.stringify({vehicle: $('vehicle').value})});
    session = (await r.json()).session_id;
    running = true; t0 = performance.now(); $('stop').disabled = false; $('vehicle').disabled = true;
    loop();
  }
  async function stop(){
    running = false; $('stop').disabled = true;
    if (stream) stream.getTracks().forEach(function(t){ t.stop(); });
    if (watchId != null) navigator.geolocation.clearWatch(watchId);
    if (session) {
      var r = await fetch('/api/live/stop', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({session_id: session})});
      addFound((await r.json()).new_potholes);
    }
    session = null; $('start').disabled = false; $('vehicle').disabled = false;
    ctx.clearRect(0, 0, overlay.width, overlay.height); banner(null, null);
    $('stats').textContent = 'Stopped · ' + found + ' pothole(s) saved this ride.';
  }
  $('start').onclick = start; $('stop').onclick = stop;
  window.addEventListener('pagehide', function(){
    if (session) navigator.sendBeacon('/api/live/stop', new Blob([JSON.stringify({session_id: session})], {type: 'application/json'}));
  });
})();
</script>"""

JOB = """
<div class="card"><h2 style="margin-top:0">{{ job.filename }} <span class="mute">({{ job.vehicle }})</span></h2>
<p>Status: <b>{{ job.status }}</b> {{ job.progress }}</p>{% if job.error %}<pre>{{ job.error }}</pre>{% endif %}
{% if s %}<p class="mute">Model {{ s.model }} · {{ s.frames }} frame(s) · {{ s.processing_fps }} FPS · {{ s.potholes }} pothole(s)</p>
{% if media_url %}{% if s.source_kind == 'photo' %}<img class="media" src="{{ media_url }}">{% else %}
<video controls src="{{ media_url }}"></video><p class="mute">If the video does not play, <a href="{{ media_url }}">download it</a>.</p>{% endif %}{% endif %}{% endif %}</div>
{% if s and s.events %}<div class="card wrap"><h3 style="margin-top:0">Detected potholes</h3><table><tr><th>#</th><th>Risk</th><th>Depth cm</th><th>L × W cm</th><th>Area cm²</th>
<th>Volume cm³</th><th>Method</th><th>Location</th><th>Ward</th></tr>{% for e in s.events %}<tr><td>{{ e.track_id }}</td>
<td><span class="pill {{e.risk_level}}">{{ e.risk_level }}</span></td><td>{{ '%.1f'|format(e.depth_cm) }}</td>
<td>{{ '%.0f'|format(e.length_cm) }} × {{ '%.0f'|format(e.width_cm) }}</td><td>{{ '%.0f'|format(e.area_cm2) }}</td><td>{{ '%.0f'|format(e.volume_cm3) }}</td>
<td>{{ e.measurement_method }}{% if e.estimated %} <span class="est">estimated</span>{% endif %}</td>
<td>{{ e.lat }}, {{ e.lon }}<br><span class="mute">{{ loc(e) }}</span></td><td>{{ e.ward_name }}</td></tr>{% endfor %}</table>
<div class="snaps">{% for u in snaps %}<a href="{{u}}"><img src="{{u}}"></a>{% endfor %}</div></div>{% endif %}"""

WARDS = """<div class="card wrap"><h2 style="margin-top:0">GHMC ward dashboard</h2><table><tr><th>Ward</th><th>Open</th>{% for l in levels %}<th>{{l}}</th>{% endfor %}</tr>
{% for wid, rows in wards.items() %}<tr><td><a href="/ward/{{wid}}">{{ rows[0].get('ward_name', wid) }} ({{wid}})</a></td>
<td>{{ rows|selectattr('status','ne','repaired')|list|length }}</td>{% for l in levels %}<td>{{ rows|selectattr('risk_level','eq',l)|list|length }}</td>{% endfor %}</tr>
{% else %}<tr><td colspan="6" class="mute">No potholes reported yet.</td></tr>{% endfor %}</table></div>"""

WARD = """<div class="card wrap"><h2 style="margin-top:0">{{ name }} ({{ wid }})</h2><table><tr><th>Risk</th><th>Depth cm</th><th>Area cm²</th><th>Method</th>
<th>Reports</th><th>Last seen (UTC)</th><th>Location</th><th>Status</th></tr>{% for r in rows %}<tr><td><span class="pill {{r.risk_level}}">{{r.risk_level}}</span></td>
<td>{{ '%.1f'|format(r.depth_cm) }}</td><td>{{ '%.0f'|format(r.area_cm2) }}</td><td>{{ r.measurement_method }}{% if r.estimated %} <span class="est">estimated</span>{% endif %}</td>
<td>{{ r.reports }}</td><td>{{ r.last_seen }}</td><td><a href="/map?focus={{r.pothole_id}}">{{ r.lat }}, {{ r.lon }}</a><br><span class="mute">{{ loc(r) }}</span></td>
<td><form method="post" action="/api/potholes/{{r.pothole_id}}/status" style="display:flex;gap:6px">
<select name="status">{% for s in statuses %}<option {% if s == r.status %}selected{% endif %}>{{s}}</option>{% endfor %}</select><button>Save</button></form></td></tr>{% endfor %}</table></div>"""


def build_map(rows: list[dict[str, Any]], focus: str | None = None) -> folium.Map:
    """Folium map with one marker per pothole, coloured by risk level."""
    cfg = load_config("dashboard")["map"]
    colors = load_config("risk")["colors_hex"]
    default = load_config("location")["default_fix"]
    center = next(([r["lat"], r["lon"]] for r in rows if r["pothole_id"] == focus), None)
    if center is None and rows:
        center = [sum(r["lat"] for r in rows) / len(rows), sum(r["lon"] for r in rows) / len(rows)]
    fmap = folium.Map(location=center or [default["lat"], default["lon"]], zoom_start=cfg["zoom"], tiles=cfg["tiles"])
    for r in rows:
        est = "<br><b style='color:#b45309'>ESTIMATED (camera-only)</b>" if r.get("estimated") else ""
        popup = (
            f"<b>{r['risk_level']}</b> pothole{est}<br>depth {r['depth_cm']:.1f} cm · "
            f"{r['length_cm']:.0f}×{r['width_cm']:.0f} cm<br>area {r['area_cm2']:.0f} cm² · {r['vehicle_type']}<br>"
            f"location: {location_text(r)}<br>ward {r.get('ward_name', '')} · reports {r['reports']} · {r['status']}"
        )
        folium.CircleMarker(
            location=[r["lat"], r["lon"]],
            radius=cfg["marker_radius"][r["risk_level"]],
            color=colors[r["risk_level"]],
            fill=True,
            fill_opacity=cfg["repaired_opacity"] if r["status"] == "repaired" else cfg["open_opacity"],
            dash_array="4" if r.get("estimated") else None,
            popup=folium.Popup(popup, max_width=280),
            tooltip=f"{r['risk_level']}{' (est.)' if r.get('estimated') else ''}",
        ).add_to(fmap)
    return fmap


def create_app(
    store: PotholeStore | None = None,
    pipeline_factory: Callable[[str, GpsProvider | None], Any] | None = None,
    detector: Any | None = None,
    dispatcher: Any | None = None,
) -> Flask:
    """Build the Flask app. Every argument can be injected for tests."""
    cfg = load_config("dashboard")
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = cfg["max_upload_mb"] * 1024 * 1024
    store = store or PotholeStore()
    upload_dir = project_path(cfg["upload_dir"])
    jobs: dict[str, Job] = {}
    jobs_lock = threading.Lock()
    job_executor = ThreadPoolExecutor(max_workers=1)    # one upload job at a time
    alert_executor = ThreadPoolExecutor(max_workers=1)  # alerts never block live frames
    sessions: dict[str, LiveSession] = {}
    sessions_lock = threading.Lock()
    detector_holder: list[Any] = [detector] if detector is not None else []
    dispatcher_holder: list[Any] = [dispatcher] if dispatcher is not None else []
    detector_lock = threading.Lock()
    allowed = set(cfg["allowed_photo_ext"]) | set(cfg["allowed_video_ext"])
    levels = [lvl.value for lvl in RiskLevel]
    vehicles = [v.value for v in VehicleType]
    colors = load_config("risk")["colors_hex"]
    default_fix = load_config("location")["default_fix"]

    def get_detector() -> Any:
        with detector_lock:
            if not detector_holder:
                from detection.detector import PotholeDetector

                detector_holder.append(PotholeDetector())
            return detector_holder[0]

    def get_dispatcher() -> Any:
        if not dispatcher_holder:
            from alerts.dispatcher import AlertDispatcher

            dispatcher_holder.append(AlertDispatcher())
        return dispatcher_holder[0]

    def make_pipeline(vehicle: str, gps: GpsProvider | None, live: bool = False) -> Any:
        from pipeline.run import PotholePipeline

        disp = AsyncDispatcher(get_dispatcher(), alert_executor) if live else get_dispatcher()
        return PotholePipeline(vehicle=vehicle, detector=get_detector(), gps=gps, dispatcher=disp)

    factory = pipeline_factory or (lambda vehicle, gps: make_pipeline(vehicle, gps))

    def page(title: str, body: str, refresh: bool = False, head: str = "") -> str:
        return render_template_string(BASE, title=title, body=body, refresh=refresh, head=head)

    def media_url(path: str | None) -> str | None:
        if not path:
            return None
        try:
            rel = Path(path).resolve().relative_to(RESULTS_DIR.resolve())
        except ValueError:
            return None
        return url_for("media", filename=rel.as_posix())

    def run_job(job: Job, path: Path, gps: GpsProvider | None) -> None:
        job.status = "running"
        try:
            pipe = factory(job.vehicle, gps)

            def progress(done: int, total: int | None) -> None:
                job.progress = f"{done}/{total} frames" if total else f"{done} frames"

            result = pipe.run(path, progress=progress)
            for event in result.events:
                store.upsert(event.to_dict())
            job.summary = result.summary()
            job.status = "done"
        except Exception as exc:  # surfaced on the job page
            job.status, job.error = "failed", f"{type(exc).__name__}: {exc}"

    # ---- live sessions ----------------------------------------------------------
    def close_session(ls: LiveSession) -> list[Any]:
        with ls.lock:
            events = ls.session.close() if ls.session is not None else []
            ls.session = None
        for e in events:
            store.upsert(e.to_dict())
        ls.potholes += len(events)
        return events

    def reap_idle() -> None:
        limit = cfg["live"]["session_timeout_s"]
        with sessions_lock:
            stale = [s for s in sessions.values() if time.monotonic() - s.last_seen > limit]
            for s in stale:
                sessions.pop(s.session_id, None)
        for s in stale:
            close_session(s)

    def fix_from_form(form: Any) -> GeoFix:
        try:
            lat, lon = float(form["lat"]), float(form["lon"])
        except (KeyError, ValueError):
            return StaticGps(source="default").fix
        acc = float(form["accuracy"]) if form.get("accuracy") else None
        speed = float(form["speed_kmh"]) if form.get("speed_kmh") else None
        return GeoFix(lat, lon, speed, "device", acc)

    # ---- pages ------------------------------------------------------------------
    @app.get("/")
    def index() -> str:
        rows = store.all()
        counts = {lvl: sum(1 for r in rows if r["risk_level"] == lvl and r["status"] != "repaired") for lvl in levels}
        with jobs_lock:
            recent = list(reversed(list(jobs.values())))[:10]
        body = render_template_string(
            INDEX, vehicles=vehicles, levels=levels, counts=counts, open_count=sum(counts.values()), jobs=recent,
            geo_json=json.dumps(cfg["geolocation"]),
        )
        return page("Pothole Risk System", body)

    @app.get("/live")
    def live_page() -> str:
        live_cfg = {**cfg["live"], "geo": cfg["geolocation"], "colors": colors,
                    "default_lat": default_fix["lat"], "default_lon": default_fix["lon"]}
        body = render_template_string(LIVE, vehicles=vehicles, cfg_json=json.dumps(live_cfg))
        return page("Live ride", body, head=LIVE_HEAD)

    @app.post("/analyze")
    def analyze() -> Any:
        file = request.files.get("file")
        if file is None or not file.filename:
            abort(400, "no file uploaded")
        name = secure_filename(file.filename) or "upload"
        if Path(name).suffix.lower() not in allowed:
            abort(400, f"unsupported file type; allowed: {sorted(allowed)}")
        vehicle = request.form.get("vehicle", VehicleType.FOUR_WHEELER.value)
        if vehicle not in vehicles:
            abort(400, "bad vehicle type")
        gps: GpsProvider | None = None
        if request.form.get("lat") or request.form.get("lon"):
            try:
                lat, lon = float(request.form["lat"]), float(request.form["lon"])
                acc = float(request.form["accuracy"]) if request.form.get("accuracy") else None
            except (KeyError, ValueError):
                abort(400, "latitude/longitude must be numbers")
            source = request.form.get("loc_source", "manual")
            gps = StaticGps(lat, lon, source if source in DEVICE_SOURCES else "manual", acc)
        job = Job(uuid.uuid4().hex[:10], name, vehicle)
        dest = upload_dir / f"{job.job_id}_{name}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        file.save(dest)
        if gps is not None and dest.suffix.lower() in cfg["allowed_photo_ext"] and exif_gps(dest) is not None:
            gps = None  # the photo's own GPS (where it was taken) beats where the uploader is now
        with jobs_lock:
            jobs[job.job_id] = job
        job_executor.submit(run_job, job, dest, gps)
        return redirect(url_for("job_page", job_id=job.job_id))

    @app.get("/jobs/<job_id>")
    def job_page(job_id: str) -> str:
        job = jobs.get(job_id) or abort(404)
        s = job.summary
        snaps = [u for u in (media_url(e.get("snapshot")) for e in s.get("events", [])) if u]
        body = render_template_string(JOB, job=job, s=s, media_url=media_url(s.get("output_media")), snaps=snaps, loc=location_text)
        return page(job.filename, body, refresh=job.status in ("queued", "running"))

    @app.get("/media/<path:filename>")
    def media(filename: str) -> Any:
        return send_from_directory(RESULTS_DIR, filename)

    @app.get("/map")
    def map_page() -> str:
        return build_map(store.all(), request.args.get("focus")).get_root().render()

    @app.get("/wards")
    def wards() -> str:
        return page("GHMC wards", render_template_string(WARDS, wards=store.by_ward(), levels=levels))

    @app.get("/ward/<ward_id>")
    def ward(ward_id: str) -> str:
        rows = store.by_ward().get(ward_id) or abort(404)
        body = render_template_string(WARD, rows=rows, wid=ward_id, name=rows[0].get("ward_name", ward_id),
                                      statuses=STATUSES, loc=location_text)
        return page(f"Ward {ward_id}", body)

    # ---- pothole API -------------------------------------------------------------
    @app.get("/api/potholes")
    def list_potholes() -> Any:
        return jsonify(store.all())

    @app.post("/api/potholes")
    def ingest() -> Any:
        event = request.get_json(silent=True)
        if not isinstance(event, dict):
            return jsonify(error="expected a JSON object"), 400
        try:
            record = store.upsert(event)
        except (ValueError, KeyError) as exc:
            return jsonify(error=str(exc)), 400
        return jsonify(record), 201

    @app.post("/api/potholes/<pothole_id>/status")
    def set_status(pothole_id: str) -> Any:
        status = (request.get_json(silent=True) or {}).get("status") or request.form.get("status", "")
        try:
            record = store.set_status(pothole_id, status)
        except KeyError:
            abort(404)
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        if request.form:
            return redirect(url_for("ward", ward_id=record.get("ward_id", "unknown")))
        return jsonify(record)

    # ---- live API ---------------------------------------------------------------
    @app.post("/api/live/start")
    def live_start() -> Any:
        reap_idle()
        vehicle = (request.get_json(silent=True) or {}).get("vehicle", VehicleType.TWO_WHEELER.value)
        if vehicle not in vehicles:
            return jsonify(error="bad vehicle type"), 400
        ls = LiveSession(uuid.uuid4().hex, make_pipeline(vehicle, None, live=True))
        with sessions_lock:
            sessions[ls.session_id] = ls
        return jsonify(session_id=ls.session_id, model=ls.pipe.model_name)

    @app.post("/api/live/frame")
    def live_frame() -> Any:
        reap_idle()
        ls = sessions.get(request.form.get("session_id", ""))
        if ls is None:
            return jsonify(error="unknown or expired session; press Start again"), 404
        upload = request.files.get("frame")
        image = cv2.imdecode(np.frombuffer(upload.read(), np.uint8), cv2.IMREAD_COLOR) if upload else None
        if image is None:
            return jsonify(error="frame is not a valid image"), 400
        try:
            t = float(request.form.get("t", 0.0))
        except ValueError:
            t = 0.0
        fix = fix_from_form(request.form)
        started = time.perf_counter()
        with ls.lock:
            ls.last_seen = time.monotonic()
            if ls.session is None:
                ls.session = ls.pipe.session(SourceKind.WEBCAM, (image.shape[1], image.shape[0]),
                                             ls.pipe.new_run_dir("live-"))
            result = ls.session.step(Frame(ls.frames, t, image, SourceKind.WEBCAM), fix, draw=False)
            ls.frames += 1
        for e in result.new_events:
            store.upsert(e.to_dict())
        ls.potholes += len(result.new_events)
        warning = {"level": result.warning[0].value, "message": result.warning[1]} if result.warning else None
        return jsonify(
            tracks=result.tracks,
            warning=warning,
            new_potholes=[event_brief(e) for e in result.new_events],
            frames=ls.frames,
            frame_ms=round(1000 * (time.perf_counter() - started)),
            model=ls.pipe.model_name,
            location=fix.to_dict(),
        )

    @app.post("/api/live/stop")
    def live_stop() -> Any:
        data = request.get_json(silent=True, force=True) or {}
        with sessions_lock:
            ls = sessions.pop(str(data.get("session_id", "")), None)
        if ls is None:
            return jsonify(new_potholes=[], potholes=0)
        events = close_session(ls)
        return jsonify(new_potholes=[event_brief(e) for e in events], potholes=ls.potholes, frames=ls.frames)

    return app


def lan_addresses() -> list[str]:
    """This computer's IPv4 addresses on the local network (no network traffic)."""
    try:
        ips = socket.gethostbyname_ex(socket.gethostname())[2]
    except OSError:
        return []
    return [ip for ip in ips if not ip.startswith(("127.", "169.254."))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lan", action="store_true", help="also serve HTTPS to phones on the same Wi-Fi")
    args = parser.parse_args()

    from alerts.channels import load_env

    load_env()
    cfg = load_config("dashboard")
    app = create_app()
    print(f"\n  Laptop:  http://{cfg['host']}:{cfg['port']}")
    if args.lan:
        from werkzeug.serving import make_server

        port = cfg["lan_https"]["port"]
        https = make_server("0.0.0.0", port, app, threaded=True, ssl_context="adhoc")
        threading.Thread(target=https.serve_forever, daemon=True).start()
        for ip in lan_addresses() or ["<this-laptop-ip>"]:
            print(f"  Phone:   https://{ip}:{port}   (same Wi-Fi; accept the certificate warning once)")
    print()
    app.run(host=cfg["host"], port=cfg["port"], threaded=True)


if __name__ == "__main__":
    main()
