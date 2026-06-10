"""
4-hour rainfall nowcasting using Farneback dense optical flow.

Algorithm:
  1. Estimate pixel-wise motion from the two most recent radar frames.
  2. Extrapolate the latest frame forward at 5-min steps for 4 hours (48 steps).
  3. Apply exponential intensity decay to model precipitation dissipation.
  4. Sample the 1 km² grid cell containing (lat, lon) at every step.
"""
from __future__ import annotations

import base64
import logging
from datetime import datetime, timedelta, timezone
from io import BytesIO

import cv2
import numpy as np
import pyproj
from PIL import Image

log = logging.getLogger(__name__)

# Optical flow parameters (tuned for 1 km radar grid, 5-min cadence)
_OF_PARAMS = dict(
    pyr_scale=0.5,
    levels=4,
    winsize=21,
    iterations=4,
    poly_n=7,
    poly_sigma=1.5,
    flags=0,
)

# Intensity decay: half-life ≈ 2 h  (exp(-ln2 / 24) per 5-min step ≈ 0.972)
_DECAY_PER_STEP = 0.972

# Colour ramp (threshold mm/h → RGBA)
_RAMP = [
    (0.1, (100, 200, 255, 150)),
    (0.5, (50, 120, 255, 185)),
    (1.0, (50, 200, 50, 205)),
    (2.0, (200, 230, 0, 215)),
    (5.0, (255, 160, 0, 225)),
    (10.0, (255, 30, 30, 240)),
    (20.0, (200, 0, 255, 255)),
]


def _to_rgba(rain: np.ndarray) -> np.ndarray:
    """Map a (H, W) rainfall array (mm/h) to an (H, W, 4) RGBA image."""
    rgba = np.zeros((*rain.shape, 4), dtype=np.uint8)
    for thresh, colour in _RAMP:
        rgba[rain >= thresh] = colour
    rgba[rain < 0.1] = 0  # fully transparent below drizzle
    return rgba


class RainfallNowcaster:
    """Nowcasts 1 km² rainfall at arbitrary (lat, lon) over a 4-hour horizon."""

    def __init__(self, timestep_minutes: int = 5):
        self.dt = timestep_minutes

    # ----------------------------------------------------------- coordinate map

    def _latlon_to_rc(self, lat: float, lon: float, frame: dict) -> tuple[int, int]:
        """
        Convert (lat, lon) to (row, col) in the radar grid.
        Uses the frame's PROJ4 projection string; falls back to bilinear
        interpolation from the four corner coordinates.
        """
        projdef = frame.get("projdef", "")
        xs, ys = frame["xscale"], frame["yscale"]

        if projdef:
            try:
                proj = pyproj.Proj(projdef)
                x0, y0 = proj(frame["LL_lon"], frame["LL_lat"])
                px, py = proj(lon, lat)
                col = int(round((px - x0) / xs))
                # y-axis: LL is bottom → row 0 is top
                row = frame["ysize"] - 1 - int(round((py - y0) / ys))
                return (
                    max(0, min(row, frame["ysize"] - 1)),
                    max(0, min(col, frame["xsize"] - 1)),
                )
            except Exception as exc:
                log.debug("Projection error (%s); using corner fallback", exc)

        # Fallback: linear interpolation between corner lon/lats
        lon_min = min(frame["LL_lon"], frame["UL_lon"])
        lon_max = max(frame["LR_lon"], frame["UR_lon"])
        lat_min = min(frame["LL_lat"], frame["LR_lat"])
        lat_max = max(frame["UL_lat"], frame["UR_lat"])
        col = int((lon - lon_min) / (lon_max - lon_min) * frame["xsize"])
        row = int((lat_max - lat) / (lat_max - lat_min) * frame["ysize"])
        return (
            max(0, min(row, frame["ysize"] - 1)),
            max(0, min(col, frame["xsize"] - 1)),
        )

    # ------------------------------------------------------------ optical flow

    @staticmethod
    def _motion_field(
        f1: np.ndarray, f2: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute pixel-wise motion (vx, vy) from two consecutive radar frames.
        Pixels are displaced by (vx[r,c], vy[r,c]) between frames.
        """
        scale = max(float(f2.max()), 0.1)
        u8 = lambda a: np.clip(a / scale * 255, 0, 255).astype(np.uint8)
        flow = cv2.calcOpticalFlowFarneback(u8(f1), u8(f2), None, **_OF_PARAMS)
        return flow[..., 0], flow[..., 1]  # vx, vy

    @staticmethod
    def _extrapolate(
        latest: np.ndarray, vx: np.ndarray, vy: np.ndarray, step: int
    ) -> np.ndarray:
        """
        Advect *latest* forward by *step* time steps using the motion field.
        Applies per-step exponential decay to account for growth/dissipation.
        """
        h, w = latest.shape
        Y, X = np.meshgrid(np.arange(h, dtype=np.float32),
                           np.arange(w, dtype=np.float32), indexing="ij")
        dx = vx * step
        dy = vy * step
        src_x = np.clip(X - dx, 0, w - 1).astype(np.float32)
        src_y = np.clip(Y - dy, 0, h - 1).astype(np.float32)
        advected = cv2.remap(
            latest.astype(np.float32), src_x, src_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        return advected * (_DECAY_PER_STEP ** step)

    # ------------------------------------------------------------- public API

    def predict(
        self,
        frames: list[dict],
        lat: float,
        lon: float,
        horizon_minutes: int = 240,
    ) -> dict:
        """
        Predict rainfall at (lat, lon) for the next *horizon_minutes*.

        Returns a dict with:
          timestamps       – ISO-8601 strings at 5-min intervals
          rainfall_mm_h    – predicted rain rate at each step
          total_accumulation_mm
          peak_rate_mm_h
        """
        if len(frames) < 2:
            raise ValueError("Need at least 2 radar frames")

        latest = frames[-1]
        row, col = self._latlon_to_rc(lat, lon, latest)

        if not (0 <= row < latest["ysize"] and 0 <= col < latest["xsize"]):
            raise ValueError(
                f"({lat:.4f}, {lon:.4f}) falls outside the radar grid"
            )

        f1 = np.nan_to_num(frames[-2]["data"], nan=0.0)
        f2 = np.nan_to_num(latest["data"], nan=0.0)
        vx, vy = self._motion_field(f1, f2)

        try:
            base_ts = datetime.fromisoformat(latest["timestamp"])
        except Exception:
            base_ts = datetime.now(timezone.utc)

        n_steps = horizon_minutes // self.dt
        timestamps = [base_ts.isoformat()]
        rainfall = [float(np.nan_to_num(latest["data"][row, col], nan=0.0))]

        for step in range(1, n_steps + 1):
            ext = self._extrapolate(f2, vx, vy, step)
            timestamps.append((base_ts + timedelta(minutes=self.dt * step)).isoformat())
            rainfall.append(float(max(0.0, ext[row, col])))

        total_mm = sum(r * (self.dt / 60.0) for r in rainfall[1:])

        return {
            "timestamps": timestamps,
            "rainfall_mm_h": [round(r, 3) for r in rainfall],
            "total_accumulation_mm": round(total_mm, 2),
            "peak_rate_mm_h": round(max(rainfall), 2),
            "location": {"lat": lat, "lon": lon},
            "grid_cell": {"row": row, "col": col},
            "horizon_minutes": horizon_minutes,
            "demo_mode": latest.get("_demo", False),
        }

    def frame_to_overlay(
        self, frame: dict
    ) -> tuple[str, list[list[float]]]:
        """
        Render a radar frame as a base64-encoded PNG suitable for
        Leaflet's L.imageOverlay, together with its [[S,W],[N,E]] bounds.
        """
        rain = np.nan_to_num(frame["data"], nan=0.0)
        rgba = _to_rgba(rain)
        img = Image.fromarray(rgba, mode="RGBA")
        buf = BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()

        south = min(frame["LL_lat"], frame["LR_lat"])
        north = max(frame["UL_lat"], frame["UR_lat"])
        west = min(frame["LL_lon"], frame["UL_lon"])
        east = max(frame["LR_lon"], frame["UR_lon"])

        return b64, [[south, west], [north, east]]
