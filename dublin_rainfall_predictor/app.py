"""
Dublin Rainfall Predictor — FastAPI backend

Endpoints
---------
GET  /                   HTML frontend
GET  /api/radar-overlay  Current radar as base64 PNG + Leaflet bounds
POST /api/predict        {lat, lon} → 4-hour rainfall forecast
GET  /api/health         Liveness check
"""
import logging
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, field_validator

from nowcaster import RainfallNowcaster
from radar_fetcher import RadarFetcher

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
log = logging.getLogger(__name__)

app = FastAPI(
    title="Dublin Rainfall Predictor",
    description="1 km² rainfall nowcasting via Met Éireann radar",
    version="1.0.0",
)

_static = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(_static)), name="static")

fetcher = RadarFetcher()
nowcaster = RainfallNowcaster(timestep_minutes=5)

# Dublin county bounding box with a small buffer
_LAT_MIN, _LAT_MAX = 52.9, 53.85
_LON_MIN, _LON_MAX = -6.85, -5.80


# ─────────────────────────────────────────── models

class LocationRequest(BaseModel):
    lat: float
    lon: float

    @field_validator("lat")
    @classmethod
    def _check_lat(cls, v: float) -> float:
        if not (_LAT_MIN <= v <= _LAT_MAX):
            raise ValueError(
                f"Latitude {v} is outside Dublin county "
                f"({_LAT_MIN}–{_LAT_MAX}°N)"
            )
        return v

    @field_validator("lon")
    @classmethod
    def _check_lon(cls, v: float) -> float:
        if not (_LON_MIN <= v <= _LON_MAX):
            raise ValueError(
                f"Longitude {v} is outside Dublin county "
                f"({_LON_MIN}–{_LON_MAX}°E)"
            )
        return v


# ─────────────────────────────────────────── routes

@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def root() -> str:
    return (_static / "index.html").read_text(encoding="utf-8")


@app.get("/api/radar-overlay")
async def radar_overlay():
    """
    Return the latest radar frame as a base64 PNG with geographic bounds
    so the frontend can render it as a Leaflet ImageOverlay.
    """
    frames = await fetcher.get_recent_frames(n=1)
    if not frames:
        raise HTTPException(503, detail="Met Éireann radar data unavailable")

    b64, bounds = nowcaster.frame_to_overlay(frames[-1])
    return {
        "image": b64,
        "bounds": bounds,
        "timestamp": frames[-1]["timestamp"],
    }


@app.post("/api/predict")
async def predict(req: LocationRequest):
    """
    Predict rainfall at the 1 km² cell containing (lat, lon).
    Returns 5-min interval forecasts for the next 4 hours.
    """
    frames = await fetcher.get_recent_frames(n=6)
    if len(frames) < 2:
        raise HTTPException(
            503, detail="Insufficient radar frames for nowcasting (need ≥ 2)"
        )

    try:
        result = nowcaster.predict(frames, req.lat, req.lon, horizon_minutes=240)
    except ValueError as exc:
        raise HTTPException(422, detail=str(exc))
    except Exception as exc:
        log.exception("Nowcasting error")
        raise HTTPException(500, detail=str(exc))

    return result


@app.get("/api/health")
async def health():
    return {"status": "ok"}


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
