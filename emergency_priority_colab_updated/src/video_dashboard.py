"""
Stage 9: Flask dashboard for the video-based emergency vehicle priority prototype.

Run from the project root:
    python src/video_dashboard.py

This dashboard READS existing output files only. It does not control real traffic signals.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from flask import Flask, abort, jsonify, render_template_string, send_file

ROOT = Path(__file__).resolve().parents[1]

OUTPUTS = {
    "event_log": ROOT / "outputs" / "red_light_test" / "traci_fcfs_results" / "fcfs_event_log.csv",
    "vehicle_trace": ROOT / "outputs" / "red_light_test" / "traci_fcfs_results" / "fcfs_vehicle_trace.csv",
    "summary": ROOT / "outputs" / "red_light_test" / "traci_fcfs_results" / "fcfs_summary.json",
    "video": ROOT / "outputs" / "stage8_1_video_detection" / "video_detections_annotated_h264.mp4",
    "detections": ROOT / "outputs" / "stage8_1_video_detection" / "video_detections.csv",
    "lane_mapping": ROOT / "outputs" / "stage8_2_lane_identification" / "video_verified_lane_mapping.csv",
}

app = Flask(__name__)


def read_csv_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def file_status() -> dict[str, bool]:
    return {key: path.exists() for key, path in OUTPUTS.items()}


@app.get("/")
def dashboard():
    return render_template_string(PAGE)


@app.get("/api/data")
def api_data():
    event_rows = read_csv_rows(OUTPUTS["event_log"])
    trace_rows = read_csv_rows(OUTPUTS["vehicle_trace"])
    summary = read_json(OUTPUTS["summary"])
    detection_rows = read_csv_rows(OUTPUTS["detections"])
    lane_rows = read_csv_rows(OUTPUTS["lane_mapping"])

    # Keep the browser payload focused; full CSVs remain downloadable.
    recent_trace = trace_rows[-120:]
    recent_detections = detection_rows[-100:]

    return jsonify({
        "files": file_status(),
        "summary": summary,
        "events": event_rows,
        "trace": recent_trace,
        "lane_mapping": lane_rows,
        "detection_count": len(detection_rows),
        "detection_preview": recent_detections,
    })


@app.get("/video")
def video():
    path = OUTPUTS["video"]
    if not path.exists():
        abort(404, description="Annotated video not found. Run Stage 8.1 first.")
    return send_file(path, mimetype="video/mp4", conditional=True)


@app.get("/download/<name>")
def download(name: str):
    allowed = {
        "fcfs_event_log.csv": OUTPUTS["event_log"],
        "fcfs_vehicle_trace.csv": OUTPUTS["vehicle_trace"],
        "fcfs_summary.json": OUTPUTS["summary"],
        "video_detections.csv": OUTPUTS["detections"],
        "video_verified_lane_mapping.csv": OUTPUTS["lane_mapping"],
    }
    path = allowed.get(name)
    if path is None:
        abort(404)
    if not path.exists():
        abort(404, description=f"{name} is not available yet.")
    return send_file(path, as_attachment=True, download_name=name)


PAGE = r"""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Emergency Vehicle Priority System</title>
<style>
:root{font-family:Arial,sans-serif;color:#172033;background:#f3f6fb}
*{box-sizing:border-box}body{margin:0}header{background:#14233b;color:white;padding:22px 4vw}
header h1{font-size:23px;margin:0 0 7px}header p{margin:0;color:#cbd5e1;font-size:13px}
main{max-width:1400px;margin:22px auto;padding:0 18px}
.notice{background:#fff7df;border:1px solid #f2d48a;padding:12px 15px;border-radius:10px;font-size:13px;margin-bottom:18px}
.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:13px}
.card{background:white;border:1px solid #e1e7f0;border-radius:12px;padding:16px;box-shadow:0 2px 8px #16243a0a}
.metric small{color:#64748b;font-size:12px}.metric strong{display:block;font-size:23px;margin-top:8px;overflow-wrap:anywhere}
.section{margin-top:18px}.section h2{font-size:17px;margin:0 0 12px}
.two{display:grid;grid-template-columns:1.2fr 1fr;gap:14px}
video{width:100%;max-height:440px;background:#101827;border-radius:8px}
table{border-collapse:collapse;width:100%;font-size:12px}th,td{text-align:left;padding:9px 8px;border-bottom:1px solid #edf0f5;vertical-align:top}
th{color:#526178;background:#f8fafc;position:sticky;top:0}
.table-wrap{max-height:300px;overflow:auto}.muted{color:#64748b;font-size:12px}
.pill{display:inline-block;padding:4px 8px;border-radius:20px;background:#e8f7ee;color:#17663a;font-size:11px}
.warn{background:#fff2dd;color:#8b5200}.files a{display:inline-block;margin:5px 9px 5px 0;color:#1757a6;font-size:12px}
.status{font-size:12px;margin:5px 0}.dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:6px;background:#dc5555}.ok{background:#23985b}
@media(max-width:850px){.grid{grid-template-columns:repeat(2,1fr)}.two{grid-template-columns:1fr}}
@media(max-width:480px){.grid{grid-template-columns:1fr}header h1{font-size:19px}}
</style>
</head>
<body>
<header>
  <h1>AI-Based Emergency Vehicle Priority Traffic System</h1>
  <p>Pre-recorded video detection · Emergency verification · SUMO FCFS simulation dashboard</p>
</header>
<main>
  <div class="grid">
    <div class="card metric"><small>Verified video tracks registered</small><strong id="tracks">—</strong></div>
    <div class="card metric"><small>Emergency requests served</small><strong id="served">—</strong></div>
    <div class="card metric"><small>Priority green grant time</small><strong id="green">—</strong></div>
    <div class="card metric"><small>Controller final stage</small><strong id="stage">—</strong></div>
  </div>

  <div class="section two">
    <section class="card">
      <h2>Annotated input video</h2>
      <video id="video" controls preload="metadata">
        <source src="video" type="video/mp4">
        Your browser does not support video playback.
      </video>
      <p class="muted">Stage 8.1 annotated video output</p>
    </section>
    <section class="card">
      <h2>Run summary</h2>
      <div id="summary" class="muted">Loading summary…</div>
      <h2 style="margin-top:20px">Output file availability</h2>
      <div id="files"></div>
    </section>
  </div>

  <section class="card section">
    <h2>Video-to-SUMO lane mapping</h2>
    <div class="table-wrap"><table><thead id="lane-head"></thead><tbody id="lanes"></tbody></table></div>
    <p class="muted">Mapping is provisional and requires scene calibration for real-world correspondence.</p>
  </section>

  <section class="card section">
    <h2>FCFS event history</h2>
    <div class="table-wrap"><table><thead><tr><th>Time (s)</th><th>Event</th><th>Vehicle</th><th>Details</th></tr></thead><tbody id="events"></tbody></table></div>
  </section>

  <section class="card section">
    <h2>Vehicle distance, speed and ETA trace</h2>
    <div class="table-wrap"><table><thead id="trace-head"></thead><tbody id="trace"></tbody></table></div>
    <p class="muted">These values are from SUMO vehicle state in this integration run, not measurements calculated from the source video.</p>
  </section>

  <section class="card section">
    <h2>Downloads</h2>
    <div class="files">
      <a href="download/fcfs_event_log.csv">FCFS event log</a>
      <a href="download/fcfs_vehicle_trace.csv">FCFS vehicle trace</a>
      <a href="download/fcfs_summary.json">FCFS summary JSON</a>
      <a href="download/video_detections.csv">Video detections CSV</a>
      <a href="download/video_verified_lane_mapping.csv">Verified lane mapping CSV</a>
    </div>
  </section>
  <p class="muted" id="updated">Loading dashboard data…</p>
</main>
<script>
const $ = id => document.getElementById(id);
function esc(v){return String(v ?? "").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));}
function tableRows(target, rows, columns){
  $(target).innerHTML = rows.length ? rows.map(r=>"<tr>"+columns.map(c=>"<td>"+esc(r[c])+"</td>").join("")+"</tr>").join("") : "<tr><td colspan='"+columns.length+"'>No data available</td></tr>";
}
function dynamicTable(headId, bodyId, rows){
  const cols = rows.length ? Object.keys(rows[0]) : [];
  $(headId).innerHTML = cols.length ? "<tr>"+cols.map(c=>"<th>"+esc(c)+"</th>").join("")+"</tr>" : "";
  tableRows(bodyId, rows, cols.length ? cols : ["No data"]);
}
async function loadDashboard(){
  try{
    const response = await fetch("api/data");
    if(!response.ok) throw new Error("Could not load dashboard data");
    const d = await response.json(), s = d.summary || {};
    $("tracks").textContent = (s.video_tracks_registered || []).join(", ") || "0";
    $("served").textContent = (s.served_order || []).length;
    const greenTimes = s.green_grant_times_s || {};
    $("green").textContent = Object.keys(greenTimes).length ? Object.values(greenTimes).map(x=>x+" s").join(", ") : "—";
    $("stage").textContent = s.controller_final_stage || "—";
    $("summary").innerHTML = [
      ["Mode",s.mode],["Simulation end",s.simulation_end_time_s == null ? null : s.simulation_end_time_s+" s"],
      ["Requested order",(s.requested_order || []).join(", ")],["Served order",(s.served_order || []).join(", ")],
      ["FCFS order",s.fcfs_order_success],["All requests served",s.all_requested_vehicles_served],
      ["Mapping status",s.mapping_status],["Time offset",s.video_sumo_time_offset == null ? "Not calibrated / not used" : s.video_sumo_time_offset]
    ].filter(x=>x[1] !== undefined && x[1] !== null).map(x=>"<p><b>"+esc(x[0])+":</b> "+esc(x[1])+"</p>").join("");
    $("files").innerHTML = Object.entries(d.files).map(([k,v])=>"<div class='status'><span class='dot "+(v?"ok":"")+"'></span>"+esc(k.replaceAll("_"," "))+"</div>").join("");
    tableRows("events",d.events,["time_s","event","vehicle_id","details"]);
    dynamicTable("lane-head","lanes",d.lane_mapping);
    dynamicTable("trace-head","trace",d.trace);
    $("updated").textContent = "Dashboard data loaded. Detection rows available: "+d.detection_count;
  }catch(e){    $("summary").textContent = "Dashboard data could not be loaded: " + e.message;    $("updated").textContent = "Load error: " + e.message;  }
}
loadDashboard();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    print("=" * 65)
    print("STAGE 9 — VIDEO-BASED SYSTEM DASHBOARD")
    print("=" * 65)
    print(f"Project folder: {ROOT}")
    print("Open in browser: http://127.0.0.1:5000")
    print("Simulation dashboard only — no real traffic signal control.")
    app.run(host="127.0.0.1", port=5000, debug=False)
