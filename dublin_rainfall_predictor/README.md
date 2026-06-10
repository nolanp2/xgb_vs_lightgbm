# Dublin Rainfall Predictor

A web app that predicts rainfall in any **1 km² area within Dublin county** over
a **4-hour window**, using live radar data from Met Éireann.

## How it works

| Layer | Detail |
|---|---|
| **Data source** | Met Éireann composite radar — ODIM HDF5, 1 km grid, 5-min cadence |
| **Nowcasting** | Farneback dense optical flow to estimate storm motion; advects the latest radar frame forward in 5-min steps with exponential intensity decay (half-life ≈ 2 h) |
| **Coordinate mapping** | Pyproj converts user-selected lat/lon to the radar grid cell using the LCC projection stored inside the HDF5 file |
| **Fallback** | If the Met Éireann API is unreachable, synthetic Gaussian rain-cell frames are used so the UI always works |

## Quick start

```bash
cd dublin_rainfall_predictor

# Python 3.11+ recommended
pip install -r requirements.txt

python app.py
# → open http://localhost:8000
```

### System dependencies

`pyproj` requires the **PROJ** library; `h5py` requires **libhdf5**.

```bash
# Debian / Ubuntu
sudo apt-get install -y libproj-dev libhdf5-dev

# macOS (Homebrew)
brew install proj hdf5
```

## API reference

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Frontend HTML |
| `GET` | `/api/radar-overlay` | Latest radar frame as base64 PNG + Leaflet bounds |
| `POST` | `/api/predict` | `{lat, lon}` → 4-hour 5-min-step rainfall forecast |
| `GET` | `/api/health` | Liveness check |

### `POST /api/predict` response shape

```json
{
  "timestamps": ["2024-11-01T12:00:00+00:00", ...],
  "rainfall_mm_h": [1.23, 1.45, ...],
  "total_accumulation_mm": 5.67,
  "peak_rate_mm_h": 3.21,
  "location": {"lat": 53.349, "lon": -6.260},
  "grid_cell": {"row": 271, "col": 332},
  "horizon_minutes": 240,
  "demo_mode": false
}
```

## Project structure

```
dublin_rainfall_predictor/
├── app.py              FastAPI server & REST endpoints
├── radar_fetcher.py    Met Éireann HDF5 downloader + parser
├── nowcaster.py        Optical-flow nowcasting + radar overlay renderer
├── requirements.txt
└── static/
    └── index.html      Dark-theme Leaflet map + Chart.js forecast panel
```

## Limitations & next steps

- **Horizon accuracy**: optical-flow extrapolation degrades beyond ~2 hours;
  incorporating NWP model data (Met Éireann HARMONIE) would improve 2–4 h skill.
- **Convective initiation**: new cells that form within the horizon are not
  predicted — only advection of existing precipitation is modelled.
- **Topographic enhancement**: Dublin Mountains (Wicklow uplands) can locally
  intensify rainfall; a static orographic correction layer would help.
