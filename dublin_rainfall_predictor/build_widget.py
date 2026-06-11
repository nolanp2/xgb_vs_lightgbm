#!/usr/bin/env python3
"""
Build a self-contained HTML widget:
  Left  — animated Leaflet map of Ireland rainfall radar (playable)
  Right — Chart.js rainfall forecast for the next hour at the clicked cell

All data (radar PNGs + grid values) is embedded as JSON; no server required.
Run:  python build_widget.py   →  widget.html
"""
import base64, json, sys
from io import BytesIO
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from PIL import Image

# ── Ireland radar grid ─────────────────────────────────────────────────────────
# ~1 km resolution, covers Ireland + nearby seas
GRID_H = 430          # rows  (N→S, so row 0 = northernmost)
GRID_W = 370          # cols  (W→E)
BOUNDS_SW = [51.3, -10.7]   # [lat, lon]
BOUNDS_NE = [55.6, -5.4]

# ── Time setup ─────────────────────────────────────────────────────────────────
N_HISTORY  = 18        # history frames  (90 min, 5-min steps)
N_FORECAST = 12        # forecast steps  (60 min, 5-min steps)
DT_MIN     = 5

BASE = datetime.now(timezone.utc).replace(second=0, microsecond=0)
BASE -= timedelta(minutes=BASE.minute % DT_MIN)
HISTORY_TS  = [BASE - timedelta(minutes=DT_MIN*(N_HISTORY-1-i)) for i in range(N_HISTORY)]
FORECAST_TS = [BASE + timedelta(minutes=DT_MIN*i) for i in range(1, N_FORECAST+1)]

# ── Approximate Dublin grid position ──────────────────────────────────────────
# Dublin ~53.35°N, 6.26°W
# lat fraction: (55.6-53.35)/(55.6-51.3) = 0.523  → row ≈ 225
# lon fraction: (-6.26-(-10.7))/((-5.4)-(-10.7)) = 0.838 → col ≈ 310
DUBLIN_ROW, DUBLIN_COL = 225, 310

from nowcaster import RainfallNowcaster, _to_rgba as to_rgba  # noqa: E402

_nowcaster = RainfallNowcaster(timestep_minutes=DT_MIN)


# ── Synthetic rain field generator ────────────────────────────────────────────
# True storm velocity: +4 px/frame in x (east), -4 px/frame in y (north).
# Both cells share roughly this velocity so phase-correlation can recover it.
_VX_TRUE = 4.0   # pixels per 5-min frame, eastward  (+col)
_VY_TRUE = -4.0  # pixels per 5-min frame, northward  (−row)


def _make_initial_field() -> np.ndarray:
    """Base precipitation field at t=0 (no noise yet)."""
    d = np.zeros((GRID_H, GRID_W), dtype=np.float32)
    Y, X = np.ogrid[:GRID_H, :GRID_W]

    # Cell A: heavy convective cell, starts SW Ireland
    da = np.sqrt((X - 70) ** 2 + (Y - 380) ** 2)
    d += np.exp(-da ** 2 / 45 ** 2) * 14.0

    # Cell B: wide stratiform band
    db = np.sqrt((X - 50) ** 2 + (Y - 230) ** 2)
    d += np.exp(-db ** 2 / 70 ** 2) * 3.5

    # Cell C: light shower, starts just west of Dublin
    dc = np.sqrt((X - (DUBLIN_COL - 20)) ** 2 + (Y - (DUBLIN_ROW + 8)) ** 2)
    d += np.exp(-dc ** 2 / 22 ** 2) * 2.8

    return np.clip(d, 0, None)


def _advect_field(field: np.ndarray, vx: float, vy: float) -> np.ndarray:
    """Translate *field* by (vx, vy) pixels — the advection step."""
    import cv2 as _cv2
    h, w = field.shape
    Y, X = np.meshgrid(np.arange(h, dtype=np.float32),
                       np.arange(w, dtype=np.float32), indexing="ij")
    src_x = (X - vx).astype(np.float32)
    src_y = (Y - vy).astype(np.float32)
    return _cv2.remap(field, src_x, src_y,
                      _cv2.INTER_LINEAR,
                      borderMode=_cv2.BORDER_CONSTANT, borderValue=0.0)


def make_history_frames() -> list[np.ndarray]:
    """
    Build N_HISTORY frames by advecting the initial field at (_VX_TRUE, _VY_TRUE)
    px/frame.  A small fixed-seed Gaussian perturbation is added each step to
    mimic radar measurement variability without breaking frame-to-frame coherence.
    """
    base = _make_initial_field()
    frames = [base]
    rng = np.random.default_rng(42)
    for _ in range(1, N_HISTORY):
        prev = frames[-1]
        nxt  = _advect_field(prev, _VX_TRUE, _VY_TRUE)
        # Small spatially-smooth perturbation (σ≈0.15 mm/h) — coherent, not white noise
        noise = rng.normal(0, 0.15, nxt.shape).astype(np.float32)
        frames.append(np.clip(nxt + noise, 0, None))
    return frames


import cv2 as _cv2  # noqa: E402

def frame_to_b64(rain: np.ndarray, smooth_sigma: float = 1.5) -> str:
    if smooth_sigma > 0:
        rain = _cv2.GaussianBlur(rain.astype(np.float32), ksize=(0, 0), sigmaX=smooth_sigma)
    img = Image.fromarray(to_rgba(rain), mode="RGBA")
    buf = BytesIO()
    img.save(buf, format="PNG", optimize=False)
    return base64.b64encode(buf.getvalue()).decode()


# ── Build data ─────────────────────────────────────────────────────────────────
import logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

print("Generating radar frames …")
history_fields = make_history_frames()
history_b64    = [frame_to_b64(f) for f in history_fields]
print(f"  {N_HISTORY} history frames rendered")

# Wrap history fields as minimal frame dicts for the nowcaster
_grid_meta = dict(
    projdef="",  # no proj needed — widget uses pixel coords directly
    xsize=GRID_W, ysize=GRID_H, xscale=1000.0, yscale=1000.0,
    LL_lon=BOUNDS_SW[1], LL_lat=BOUNDS_SW[0],
    UL_lon=BOUNDS_SW[1], UL_lat=BOUNDS_NE[0],
    UR_lon=BOUNDS_NE[1], UR_lat=BOUNDS_NE[0],
    LR_lon=BOUNDS_NE[1], LR_lat=BOUNDS_SW[0],
)
history_frames = [
    {"timestamp": t.isoformat(), "data": f, **_grid_meta}
    for t, f in zip(HISTORY_TS, history_fields)
]

print("Estimating storm motion + extrapolating forecast (polynomial fit) …")
forecast_fields = _nowcaster.forecast_fields(history_frames, horizon_minutes=N_FORECAST * DT_MIN)
forecast_b64    = [frame_to_b64(f) for f in forecast_fields]
print(f"  {len(forecast_fields)} forecast frames rendered")

# For the chart: embed downsampled grid (every 4th pixel) as flat JSON
# shape: (GRID_H//4, GRID_W//4)  ≈ 107×92 = ~9800 values per frame
STEP = 4
grid_h2, grid_w2 = GRID_H // STEP, GRID_W // STEP

def downsample(field):
    return field[::STEP, ::STEP].tolist()

history_grids  = [downsample(f) for f in history_fields]
forecast_grids = [downsample(f) for f in forecast_fields]

all_ts = (
    [t.strftime("%H:%M") for t in HISTORY_TS] +
    [t.strftime("%H:%M") for t in FORECAST_TS]
)

data_json = json.dumps({
    "historyB64":     history_b64,
    "forecastB64":    forecast_b64,
    "historyGrids":   history_grids,
    "forecastGrids":  forecast_grids,
    "historyTs":      [t.isoformat() for t in HISTORY_TS],
    "forecastTs":     [t.isoformat() for t in FORECAST_TS],
    "allLabels":      all_ts,
    "gridH":          grid_h2,
    "gridW":          grid_w2,
    "step":           STEP,
    "bounds":         [BOUNDS_SW, BOUNDS_NE],
    "dublinRow":      DUBLIN_ROW // STEP,
    "dublinCol":      DUBLIN_COL // STEP,
}, separators=(",", ":"))

# ── HTML template ──────────────────────────────────────────────────────────────
html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Ireland Rainfall — Radar &amp; Forecast</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" crossorigin=""/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js" crossorigin=""></script>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.2/dist/chart.umd.min.js" crossorigin=""></script>
<style>
*,*::before,*::after{{box-sizing:border-box;margin:0;padding:0}}
:root{{
  --bg:#0f172a;--surface:#1e293b;--border:#334155;
  --accent:#38bdf8;--accent2:#818cf8;--green:#4ade80;
  --yellow:#facc15;--red:#f87171;--text:#e2e8f0;--muted:#64748b;
}}
html,body{{height:100%;overflow:hidden;background:var(--bg);color:var(--text);
  font-family:'Segoe UI',system-ui,sans-serif;}}

/* ── layout ── */
.app{{display:flex;flex-direction:column;height:100%}}
header{{
  flex-shrink:0;display:flex;align-items:center;gap:12px;
  padding:10px 18px;background:var(--surface);
  border-bottom:1px solid var(--border);
}}
header h1{{font-size:1rem;color:var(--accent);letter-spacing:.03em}}
header p{{font-size:.75rem;color:var(--muted);margin-top:1px}}
.badge{{
  margin-left:auto;display:inline-flex;align-items:center;gap:5px;
  padding:3px 9px;border-radius:20px;font-size:.72rem;
  background:rgba(255,255,255,.06);
}}
.badge.demo{{color:var(--yellow)}}
.dot{{width:6px;height:6px;border-radius:50%;background:currentColor;
  animation:blink 1.8s ease-in-out infinite}}
@keyframes blink{{0%,100%{{opacity:1}}50%{{opacity:.2}}}}

.panels{{flex:1;display:flex;overflow:hidden;}}

/* ── left: map ── */
.map-panel{{
  flex:3;display:flex;flex-direction:column;min-width:0;
  border-right:1px solid var(--border);
}}
#map{{flex:1}}
.map-controls{{
  flex-shrink:0;display:flex;align-items:center;gap:10px;
  padding:8px 14px;background:var(--surface);
  border-top:1px solid var(--border);
}}
.btn-icon{{
  width:34px;height:34px;border:none;border-radius:8px;
  background:var(--accent);color:#0c1a27;font-size:1rem;
  cursor:pointer;display:flex;align-items:center;justify-content:center;
  transition:background .15s;flex-shrink:0;
}}
.btn-icon:hover{{background:#67d4fa}}
.scrubber{{flex:1;accent-color:var(--accent);cursor:pointer}}
.ts-label{{font-size:.75rem;color:var(--muted);white-space:nowrap;min-width:5ch}}
.speed-group{{display:flex;gap:4px}}
.speed-btn{{
  padding:3px 8px;border:1px solid var(--border);border-radius:5px;
  background:transparent;color:var(--muted);font-size:.72rem;cursor:pointer;
}}
.speed-btn.active{{border-color:var(--accent);color:var(--accent)}}

/* ── right: chart panel ── */
.chart-panel{{
  flex:2;display:flex;flex-direction:column;min-width:300px;max-width:440px;
}}
.chart-header{{
  flex-shrink:0;padding:12px 16px 8px;
  background:var(--surface);border-bottom:1px solid var(--border);
}}
.chart-header h2{{font-size:.75rem;color:var(--accent);text-transform:uppercase;
  letter-spacing:.08em;margin-bottom:6px}}
.loc-row{{display:flex;gap:16px;font-size:.78rem}}
.loc-row span{{color:var(--muted)}}
.loc-row b{{color:var(--text)}}
.chart-body{{
  flex:1;padding:14px 14px 10px;background:var(--bg);
  display:flex;flex-direction:column;gap:10px;overflow:hidden;
}}
.chart-wrap{{flex:1;position:relative;min-height:0}}
.stats{{display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px}}
.stat{{
  background:var(--surface);border:1px solid var(--border);
  border-radius:8px;padding:9px 11px;
}}
.stat .sl{{font-size:.65rem;color:var(--muted);text-transform:uppercase;
  letter-spacing:.06em}}
.stat .sv{{font-size:1.3rem;font-weight:700;color:var(--accent);line-height:1.15;
  margin-top:2px}}
.stat .su{{font-size:.65rem;color:var(--muted)}}
.stat.pk .sv{{color:var(--accent2)}}

.hint-overlay{{
  position:absolute;inset:0;display:flex;align-items:center;
  justify-content:center;pointer-events:none;
}}
.hint-text{{
  font-size:.82rem;color:var(--muted);text-align:center;
  padding:12px;background:rgba(15,23,42,.8);border-radius:8px;
  border:1px solid var(--border);
}}

/* forecast / history divider */
.divider-label{{
  font-size:.68rem;color:var(--muted);text-align:center;
  padding:2px 0;letter-spacing:.05em;
}}
</style>
</head>
<body>
<div class="app">
<header>
  <div>
    <h1>Ireland Rainfall Predictor</h1>
    <p>Animated radar (90 min history) &nbsp;·&nbsp; Click map for 60-min forecast</p>
  </div>
  <span class="badge demo"><span class="dot"></span>&nbsp;DEMO — synthetic data</span>
</header>

<div class="panels">

  <!-- ── LEFT: MAP ── -->
  <div class="map-panel">
    <div id="map"></div>
    <div class="map-controls">
      <button class="btn-icon" id="btn-play" title="Play/Pause">▶</button>
      <span class="ts-label" id="ts-label">--:--</span>
      <input type="range" class="scrubber" id="scrubber" min="0" step="1" value="0"/>
      <div class="speed-group" id="speed-group">
        <button class="speed-btn active" data-fps="3">1×</button>
        <button class="speed-btn" data-fps="6">2×</button>
        <button class="speed-btn" data-fps="12">4×</button>
      </div>
    </div>
  </div>

  <!-- ── RIGHT: CHART ── -->
  <div class="chart-panel">
    <div class="chart-header">
      <h2>60-min Rainfall Forecast</h2>
      <div class="loc-row" id="loc-row">
        <div><span>Lat </span><b id="lv-lat">—</b></div>
        <div><span>Lon </span><b id="lv-lon">—</b></div>
        <div><span>Cell </span><b id="lv-cell">—</b></div>
      </div>
    </div>
    <div class="chart-body">
      <div class="chart-wrap">
        <canvas id="fc-chart"></canvas>
        <div class="hint-overlay" id="hint-overlay">
          <div class="hint-text">Click anywhere on the map<br>to see the rainfall forecast</div>
        </div>
      </div>
      <div class="stats">
        <div class="stat">
          <div class="sl">Now</div>
          <div class="sv" id="sv-now">—</div>
          <div class="su">mm/h</div>
        </div>
        <div class="stat pk">
          <div class="sl">Peak (1 h)</div>
          <div class="sv" id="sv-peak">—</div>
          <div class="su">mm/h</div>
        </div>
        <div class="stat">
          <div class="sl">Total (1 h)</div>
          <div class="sv" id="sv-total">—</div>
          <div class="su">mm</div>
        </div>
      </div>
    </div>
  </div>

</div><!-- .panels -->
</div><!-- .app -->

<script>
'use strict';
const D = {data_json};

// ── Map setup ─────────────────────────────────────────────────────────────────
const map = L.map('map', {{center:[53.4,-8.2],zoom:6,zoomControl:true}});
L.tileLayer('https://{{s}}.basemaps.cartocdn.com/dark_nolabels/{{z}}/{{x}}/{{y}}{{r}}.png',{{
  attribution:'© OSM © CARTO',subdomains:'abcd',maxZoom:18,
}}).addTo(map);
// Subtle country label layer on top
L.tileLayer('https://{{s}}.basemaps.cartocdn.com/dark_only_labels/{{z}}/{{x}}/{{y}}{{r}}.png',{{
  attribution:'',subdomains:'abcd',maxZoom:18,pane:'shadowPane',
}}).addTo(map);

const BOUNDS = D.bounds;  // [[S,W],[N,E]]
const allB64 = [...D.historyB64, ...D.forecastB64];
const allLabels = D.allLabels;
const N_HIST = D.historyB64.length;
const N_FORE = D.forecastB64.length;
const N_TOTAL = allB64.length;

// Pre-create image overlays (one per frame)
const overlays = allB64.map((b64, i) => {{
  const ov = L.imageOverlay(`data:image/png;base64,${{b64}}`, BOUNDS, {{
    opacity: i < N_HIST ? 0.65 : 0.55,
    interactive: false,
  }});
  return ov;
}});

let currentFrame = N_HIST - 1;  // start at latest history frame
overlays[currentFrame].addTo(map);

function showFrame(idx) {{
  if (idx === currentFrame) return;
  overlays[currentFrame].remove();
  currentFrame = idx;
  overlays[currentFrame].addTo(map);
  document.getElementById('ts-label').textContent = allLabels[idx];
  document.getElementById('scrubber').value = idx;

  // Tint map controls to distinguish history vs forecast
  const ctrl = document.querySelector('.map-controls');
  ctrl.style.borderTopColor = idx >= N_HIST ? '#818cf8' : '#334155';
}}

// Marker line on chart for current playback position
let playMarkerPlugin = null;

// ── Playback ──────────────────────────────────────────────────────────────────
let playing = false;
let fps = 3;
let playTimer = null;

const btnPlay = document.getElementById('btn-play');
const scrubber = document.getElementById('scrubber');
scrubber.max = N_TOTAL - 1;
scrubber.value = currentFrame;
document.getElementById('ts-label').textContent = allLabels[currentFrame];

function tick() {{
  let next = currentFrame + 1;
  if (next >= N_TOTAL) next = 0;
  showFrame(next);
  updateChartMarker(next);
}}

function startPlay() {{
  playing = true;
  btnPlay.textContent = '⏸';
  playTimer = setInterval(tick, 1000 / fps);
}}
function stopPlay() {{
  playing = false;
  btnPlay.textContent = '▶';
  clearInterval(playTimer);
}}

btnPlay.addEventListener('click', () => playing ? stopPlay() : startPlay());
scrubber.addEventListener('input', () => {{
  stopPlay();
  showFrame(+scrubber.value);
  updateChartMarker(+scrubber.value);
}});

document.getElementById('speed-group').addEventListener('click', e => {{
  const btn = e.target.closest('.speed-btn');
  if (!btn) return;
  document.querySelectorAll('.speed-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  fps = +btn.dataset.fps;
  if (playing) {{ stopPlay(); startPlay(); }}
}});

// Auto-play on load
startPlay();

// ── Chart ─────────────────────────────────────────────────────────────────────
const ctx = document.getElementById('fc-chart').getContext('2d');

// Build full 30-label axis (18 history + 12 forecast)
const histLabels = D.historyTs.map(t => t.slice(11,16));
const foreLabels = D.forecastTs.map(t => t.slice(11,16));
const chartLabels = [...histLabels, ...foreLabels];

const chart = new Chart(ctx, {{
  type:'line',
  data:{{
    labels: chartLabels,
    datasets:[
      {{
        label:'History',
        data: new Array(N_HIST).fill(null).concat(new Array(N_FORE).fill(null)),
        borderColor:'#38bdf8',
        backgroundColor:'rgba(56,189,248,.12)',
        fill:true, tension:0.4,
        pointRadius:0, pointHoverRadius:4,
        borderWidth:2,
        segment:{{ borderDash:ctx=>undefined }},
      }},
      {{
        label:'Forecast',
        data: new Array(N_HIST).fill(null).concat(new Array(N_FORE).fill(null)),
        borderColor:'#818cf8',
        backgroundColor:'rgba(129,140,248,.10)',
        fill:true, tension:0.4,
        pointRadius:0, pointHoverRadius:4,
        borderWidth:2,
        borderDash:[5,4],
      }},
    ],
  }},
  options:{{
    responsive:true, maintainAspectRatio:false,
    animation:{{duration:300}},
    interaction:{{mode:'index',intersect:false}},
    scales:{{
      x:{{
        ticks:{{color:'#64748b',maxTicksLimit:10,font:{{size:9}}}},
        grid:{{color:'rgba(255,255,255,.04)'}},
      }},
      y:{{
        min:0,
        ticks:{{color:'#64748b',font:{{size:9}}}},
        grid:{{color:'rgba(255,255,255,.04)'}},
        title:{{display:true,text:'mm/h',color:'#64748b',font:{{size:9}}}},
      }},
    }},
    plugins:{{
      legend:{{display:false}},
      tooltip:{{
        backgroundColor:'#1e293b',titleColor:'#38bdf8',
        bodyColor:'#cbd5e1',borderColor:'#334155',borderWidth:1,
        callbacks:{{
          label:ctx=>`${{ctx.dataset.label}}: ${{ctx.parsed.y!==null?ctx.parsed.y.toFixed(2):'—'}} mm/h`,
        }},
      }},
      annotation:{{}} // placeholder for marker
    }},
  }},
  plugins:[{{
    id:'nowLine',
    afterDraw(chart){{
      const xAxis = chart.scales.x;
      const x = xAxis.getPixelForValue(N_HIST-1);
      const {{top,bottom}} = chart.chartArea;
      const ctx2 = chart.ctx;
      ctx2.save();
      ctx2.setLineDash([4,3]);
      ctx2.strokeStyle='rgba(100,116,139,.7)';
      ctx2.lineWidth=1;
      ctx2.beginPath();ctx2.moveTo(x,top);ctx2.lineTo(x,bottom);ctx2.stroke();
      ctx2.fillStyle='#64748b';ctx2.font='9px sans-serif';
      ctx2.fillText('now',x+3,top+10);
      ctx2.restore();

      // Playback cursor
      if(window._playIdx!==undefined){{
        const x2=xAxis.getPixelForValue(window._playIdx);
        ctx2.save();
        ctx2.strokeStyle='rgba(250,204,21,.6)';
        ctx2.lineWidth=1.5;
        ctx2.beginPath();ctx2.moveTo(x2,top);ctx2.lineTo(x2,bottom);ctx2.stroke();
        ctx2.restore();
      }}
    }}
  }}]
}});

function updateChartMarker(frameIdx) {{
  window._playIdx = frameIdx;
  chart.update('none');
}}

// ── Click handler ─────────────────────────────────────────────────────────────
let selectedMarker = null;
let selectedCell   = null;

map.on('click', e => {{
  const {{lat,lng}} = e.latlng;
  const [S,W] = D.bounds[0], [N,Ea] = D.bounds[1];

  // Map lat/lon → downsampled grid indices
  const rowF = (N - lat) / (N - S) * D.gridH;
  const colF = (lng - W) / (Ea - W) * D.gridW;
  const row  = Math.max(0, Math.min(D.gridH-1, Math.round(rowF)));
  const col  = Math.max(0, Math.min(D.gridW-1, Math.round(colF)));

  // 1-km cell in degrees (approximate at 53°N)
  const dLat = (N-S)/D.gridH * D.step;
  const dLon = (Ea-W)/D.gridW * D.step;
  const cellLat = N - (row+0.5)*dLat;
  const cellLon = W + (col+0.5)*dLon;

  // Draw cell rectangle
  if (selectedMarker) map.removeLayer(selectedMarker);
  selectedMarker = L.rectangle(
    [[cellLat-dLat/2,cellLon-dLon/2],[cellLat+dLat/2,cellLon+dLon/2]],
    {{color:'#facc15',weight:2,fillColor:'#facc15',fillOpacity:.12}}
  ).addTo(map);

  document.getElementById('lv-lat').textContent  = `${{cellLat.toFixed(3)}}°N`;
  document.getElementById('lv-lon').textContent  = `${{cellLon.toFixed(3)}}°E`;
  document.getElementById('lv-cell').textContent = `r${{row}} c${{col}}`;
  document.getElementById('hint-overlay').style.display = 'none';

  // Extract time series
  const histVals = D.historyGrids.map(g  => Math.max(0, g[row][col]));
  const foreVals = D.forecastGrids.map(g => Math.max(0, g[row][col]));

  // Update chart datasets
  const hData = new Array(N_HIST).fill(null).concat(new Array(N_FORE).fill(null));
  const fData = new Array(N_HIST).fill(null).concat(new Array(N_FORE).fill(null));
  histVals.forEach((v,i) => hData[i]    = +v.toFixed(3));
  foreVals.forEach((v,i) => fData[N_HIST+i] = +v.toFixed(3));

  // Join at "now" boundary so lines connect
  hData[N_HIST-1] = histVals[histVals.length-1];
  fData[N_HIST-1] = histVals[histVals.length-1];

  chart.data.datasets[0].data = hData;
  chart.data.datasets[1].data = fData;
  chart.update();

  // Stats
  const nowVal  = histVals[histVals.length-1];
  const peakVal = Math.max(...foreVals);
  const totalMm = foreVals.reduce((s,v)=>s+v*(5/60),0);

  document.getElementById('sv-now').textContent   = nowVal.toFixed(2);
  document.getElementById('sv-peak').textContent  = peakVal.toFixed(2);
  document.getElementById('sv-total').textContent = totalMm.toFixed(1);
}});

// Default: show Dublin forecast on load
setTimeout(()=>{{
  const [S,W]=D.bounds[0],[N,Ea]=D.bounds[1];
  const dLat=(N-S)/D.gridH*D.step, dLon=(Ea-W)/D.gridW*D.step;
  const r=D.dublinRow, c=D.dublinCol;
  const lat=N-(r+.5)*dLat, lng=W+(c+.5)*dLon;
  map.fireEvent('click',{{latlng:L.latLng(lat,lng)}});
}}, 800);
</script>
</body>
</html>"""

out = Path("/home/user/widget.html")
out.write_text(html)
print(f"\nWidget saved → {out}  ({out.stat().st_size//1024} KB)")
