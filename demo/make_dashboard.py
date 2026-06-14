"""SafeSight Layer 7 – Human Review Dashboard (mock UI, REAL alert data).

Generates a static, self-contained HTML page from the alert JSON produced
by run_demo.py. Production equivalent: FastAPI + WebSocket push + React,
backed by PostgreSQL alert store and S3 evidence links.
"""
from __future__ import annotations

import html
import json
import pathlib

_SEV_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}
_SEV_COLOR = {"critical": "#c62828", "high": "#ef6c00",
              "medium": "#f9a825", "low": "#2e7d32"}

_CSS = """
body{font-family:'Segoe UI',Arial,sans-serif;background:#f4f6f8;margin:0;color:#1a2733}
header{background:#0d2137;color:#fff;padding:18px 28px}
header h1{margin:0;font-size:20px} header p{margin:4px 0 0;color:#9fb3c8;font-size:13px}
.wrap{max-width:1100px;margin:24px auto;padding:0 16px}
h2{font-size:15px;color:#41566b;border-bottom:2px solid #d8e0e8;padding-bottom:6px}
.card{background:#fff;border-radius:10px;border:1px solid #dde4ea;border-left:6px solid #999;
 padding:16px 20px;margin:14px 0;box-shadow:0 1px 3px rgba(0,0,0,.06)}
.row{display:flex;gap:14px;flex-wrap:wrap;align-items:center;margin-bottom:6px}
.badge{padding:2px 10px;border-radius:12px;color:#fff;font-size:12px;font-weight:600;text-transform:uppercase}
.meta{font-size:12.5px;color:#5b6f82} .desc{font-size:14px;margin:8px 0}
.kv{font-size:12.5px;color:#34495e;background:#f0f4f8;border-radius:6px;padding:8px 12px;margin:6px 0}
.path{font-size:12px;color:#7a8ca0} .conf{font-weight:700}
.action{background:#e8f1fb;border-left:4px solid #1565c0;padding:8px 12px;font-size:13px;border-radius:4px;margin-top:8px}
.none{background:#e8f5e9;border-left:6px solid #2e7d32;padding:14px 20px;border-radius:8px;font-size:14px}
.btns{margin-top:10px}.btns span{display:inline-block;border:1px solid #b8c4d0;border-radius:6px;
 padding:5px 14px;font-size:12.5px;margin-right:8px;color:#33475c;background:#fafcfe}
footer{font-size:11.5px;color:#8aa;text-align:center;margin:30px 0}
"""


def _card(a: dict) -> str:
    c = _SEV_COLOR.get(a["severity"], "#888")
    cams = ", ".join(a["camera_ids"])
    merged = (f" · merged from {a['deduplicated_cameras']} cameras"
              if a.get("deduplicated_cameras", 1) > 1 else "")
    return f"""
<div class="card" style="border-left-color:{c}">
 <div class="row">
  <span class="badge" style="background:{c}">{a['severity']}</span>
  <strong>{html.escape(a['event_type'].replace('_',' ').title())}</strong>
  <span class="meta">{a['alert_id']} · {a['room_id']} · cams: {cams}{merged} · {a['timestamp']}</span>
  <span class="conf" style="margin-left:auto">confidence {a['confidence']:.2f}</span>
 </div>
 <div class="desc">{html.escape(a['description'])}</div>
 <div class="kv"><b>Trigger:</b> {html.escape(a['trigger_reason'])}</div>
 <div class="kv"><b>Evidence:</b> {html.escape(a['evidence_clip'])} · keyframe {html.escape(a['evidence_frame'])}</div>
 <div class="kv"><b>Uncertainty:</b> {html.escape(a['uncertainty_note'])}</div>
 <div class="path">Analysis path: {' → '.join(a['analysis_path'])}</div>
 <div class="action"><b>Recommended action:</b> {html.escape(a['recommended_action'])}</div>
 <div class="btns"><span>✔ Acknowledge</span><span>👁 Open live feed</span>
  <span>✗ Dismiss (false positive)</span><span>⤴ Escalate to supervisor</span></div>
</div>"""


def render_dashboard(scenarios: dict, out_path: pathlib.Path) -> None:
    sections = []
    for title, alerts in scenarios.items():
        body = ("".join(_card(a) for a in
                        sorted(alerts, key=lambda x: _SEV_ORDER.get(x["severity"], 9)))
                or '<div class="none">No alert generated — ordinary activity '
                   'recorded to occupancy analytics only (expected behaviour).</div>')
        sections.append(f"<h2>{html.escape(title)}</h2>{body}")
    page = f"""<!doctype html><html><head><meta charset="utf-8">
<title>SafeSight – Alert Review Queue</title><style>{_CSS}</style></head><body>
<header><h1>SafeSight · Alert Review Queue</h1>
<p>Site SYD-RC-01 · Riverside Residential Care · Reviewer: on-duty supervisor ·
Queue sorted by severity, then time · Demo build (alert data REAL pipeline output,
deep-analysis layer SIMULATED)</p></header>
<div class="wrap">{''.join(sections)}
<footer>SafeSight demo — dismiss/acknowledge actions feed the false-positive
feedback loop (reviewer labels are training data for threshold tuning).</footer>
</div></body></html>"""
    out_path.write_text(page)


if __name__ == "__main__":
    root = pathlib.Path(__file__).resolve().parent
    data = json.loads((root / "alerts" / "sample_alerts.json").read_text())
    render_dashboard(data, root / "dashboard.html")
    print("dashboard.html regenerated")
