"""
Rainfall nowcasting via FFT phase-correlation + polynomial velocity fit.

Algorithm
---------
1. For each consecutive pair of history frames, estimate the dominant
   rigid-body shift of the precipitation field using FFT phase correlation.
   This gives N-1 incremental displacement vectors (pixels / timestep).

2. Form the cumulative displacement series D(t): the total shift of the
   rain field relative to the oldest frame, at each frame time.

3. Fit D_x(t) and D_y(t) independently with a linear or quadratic
   polynomial, choosing the higher-degree fit only when its R² exceeds
   the linear fit by > 0.05 (i.e. quadratic only if the motion is
   genuinely accelerating/decelerating).

4. Extrapolate D(t) forward.  At each forecast step the additional
   displacement from the latest frame is:
       Δd = D(t_future) - D(t_latest)
   The forecast field is produced by translating (remapping) the latest
   frame spatially by Δd — no decay, no per-pixel flow, pure advection.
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

_RAMP = [
    (0.1,  (100, 200, 255, 150)),
    (0.5,  (50,  120, 255, 185)),
    (1.0,  (50,  200,  50, 205)),
    (2.0,  (200, 230,   0, 215)),
    (5.0,  (255, 160,   0, 225)),
    (10.0, (255,  30,  30, 240)),
    (20.0, (200,   0, 255, 255)),
]


def _to_rgba(rain: np.ndarray) -> np.ndarray:
    rgba = np.zeros((*rain.shape, 4), dtype=np.uint8)
    for thresh, colour in _RAMP:
        rgba[rain >= thresh] = colour
    rgba[rain < 0.1] = 0
    return rgba


# ── Phase-correlation shift estimator ─────────────────────────────────────────

def _fft_shift(
    f1: np.ndarray,
    f2: np.ndarray,
    max_shift: int = 80,
) -> tuple[float, float]:
    """
    Estimate the dominant rigid-body shift (dx, dy) between two precipitation
    fields using FFT phase-only cross-correlation.

    Positive dx → rain moved right (increasing column index).
    Positive dy → rain moved down (increasing row index).

    Phase-only correlation (Kuglin & Hines, 1975) suppresses amplitude
    differences and is robust to changes in rain-cell intensity between frames.
    A log1p transform is applied first to compress the dynamic range.

    Sub-pixel precision is obtained by fitting a parabola around the
    correlation peak along each axis independently.
    """
    # Work only on significant precipitation to avoid correlation being dominated
    # by uncorrelated background drizzle or sensor noise.
    THRESHOLD = max(0.3, float(np.percentile(f1[f1 > 0], 30)) if np.any(f1 > 0) else 0.3)
    a = np.log1p(np.where(np.nan_to_num(f1, nan=0.0) >= THRESHOLD, f1, 0.0).astype(np.float64))
    b = np.log1p(np.where(np.nan_to_num(f2, nan=0.0) >= THRESHOLD, f2, 0.0).astype(np.float64))

    a -= a.mean()
    b -= b.mean()

    A = np.fft.rfft2(a)
    B = np.fft.rfft2(b)
    cross = A.conj() * B
    amp = np.abs(cross)
    amp[amp < 1e-12] = 1e-12
    corr = np.fft.irfft2(cross / amp, s=f1.shape)
    corr = np.fft.fftshift(corr)

    cy, cx = f1.shape[0] // 2, f1.shape[1] // 2
    y0 = max(0, cy - max_shift);  y1 = min(f1.shape[0], cy + max_shift + 1)
    x0 = max(0, cx - max_shift);  x1 = min(f1.shape[1], cx + max_shift + 1)
    region = corr[y0:y1, x0:x1]

    peak_y, peak_x = np.unravel_index(np.argmax(region), region.shape)

    def _parabolic(arr, k):
        if 0 < k < len(arr) - 1:
            a_, b_, c_ = arr[k - 1], arr[k], arr[k + 1]
            den = 2.0 * b_ - a_ - c_
            if abs(den) > 1e-12:
                return k + 0.5 * (a_ - c_) / den
        return float(k)

    sub_x = _parabolic(region[peak_y, :], peak_x)
    sub_y = _parabolic(region[:, peak_x], peak_y)

    half_w = (x1 - x0) // 2
    half_h = (y1 - y0) // 2
    return float(sub_x - half_w), float(sub_y - half_h)


# ── Polynomial velocity fit ────────────────────────────────────────────────────

def _fit_poly(
    times: np.ndarray,
    cum_dx: np.ndarray,
    cum_dy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """
    Fit linear (degree 1) or quadratic (degree 2) polynomial to the
    cumulative displacement series in x and y independently.

    Quadratic is chosen for an axis only when its R² exceeds the linear
    fit's R² by more than 0.05; the final degree is max(deg_x, deg_y).

    Returns (poly_x, poly_y, degree, mean_r2).
    """
    def _r2(y, y_hat):
        ss_tot = float(np.var(y)) * len(y)
        if ss_tot < 1e-12:
            return 1.0
        return 1.0 - float(np.sum((y - y_hat) ** 2)) / ss_tot

    def _best(t, vals):
        p1 = np.polyfit(t, vals, 1)
        r2_1 = _r2(vals, np.polyval(p1, t))

        if len(t) >= 4:
            p2 = np.polyfit(t, vals, 2)
            r2_2 = _r2(vals, np.polyval(p2, t))
            if r2_2 - r2_1 > 0.05:
                return p2, 2, r2_2

        return p1, 1, r2_1

    px, deg_x, r2_x = _best(times, cum_dx)
    py, deg_y, r2_y = _best(times, cum_dy)

    # Pad lower-degree polynomial with a leading zero so both have same length
    deg = max(deg_x, deg_y)
    if len(px) < deg + 1:
        px = np.concatenate([[0.0] * (deg + 1 - len(px)), px])
    if len(py) < deg + 1:
        py = np.concatenate([[0.0] * (deg + 1 - len(py)), py])

    return px, py, deg, (r2_x + r2_y) / 2.0


# ── Spatial advection ──────────────────────────────────────────────────────────

def _advect(field: np.ndarray, ddx: float, ddy: float) -> np.ndarray:
    """
    Translate *field* by (ddx, ddy) pixels using bilinear interpolation.

    output[y, x] = field[y - ddy, x - ddx]

    Rain that was at (y, x) at t=0 will be at (y+ddy, x+ddx) at t=future,
    so the output pixel at (y+ddy, x+ddx) is sampled from (y, x).  The
    remap convention implements this correctly with no decay term.
    """
    h, w = field.shape
    Y, X = np.meshgrid(
        np.arange(h, dtype=np.float32),
        np.arange(w, dtype=np.float32),
        indexing="ij",
    )
    src_x = (X - float(ddx)).astype(np.float32)
    src_y = (Y - float(ddy)).astype(np.float32)
    return cv2.remap(
        field.astype(np.float32),
        src_x, src_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )


# ── Main class ─────────────────────────────────────────────────────────────────

class RainfallNowcaster:
    """Nowcasts rainfall at a 1 km² cell via polynomial-extrapolated advection."""

    def __init__(self, timestep_minutes: int = 5):
        self.dt = timestep_minutes

    # ── coordinate helper ──────────────────────────────────────────────────────

    def _latlon_to_rc(self, lat: float, lon: float, frame: dict) -> tuple[int, int]:
        projdef = frame.get("projdef", "")
        xs, ys = frame["xscale"], frame["yscale"]

        if projdef:
            try:
                proj = pyproj.Proj(projdef)
                x0, y0 = proj(frame["LL_lon"], frame["LL_lat"])
                px, py = proj(lon, lat)
                col = int(round((px - x0) / xs))
                row = frame["ysize"] - 1 - int(round((py - y0) / ys))
                return (
                    max(0, min(row, frame["ysize"] - 1)),
                    max(0, min(col, frame["xsize"] - 1)),
                )
            except Exception as exc:
                log.debug("Projection error: %s", exc)

        lon_min = min(frame["LL_lon"], frame["UL_lon"])
        lon_max = max(frame["LR_lon"], frame["UR_lon"])
        lat_max = max(frame["UL_lat"], frame["UR_lat"])
        lat_min = min(frame["LL_lat"], frame["LR_lat"])
        col = int((lon - lon_min) / (lon_max - lon_min) * frame["xsize"])
        row = int((lat_max - lat) / (lat_max - lat_min) * frame["ysize"])
        return (
            max(0, min(row, frame["ysize"] - 1)),
            max(0, min(col, frame["xsize"] - 1)),
        )

    # ── motion estimation ──────────────────────────────────────────────────────

    def _motion_series(
        self, fields: list[np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, float]:
        """
        Compute cumulative displacement time series from consecutive frame pairs.

        Returns (times, cum_dx, cum_dy, poly_x, poly_y, degree, r2).
        times[k] = (k+1) * dt minutes  (time of k-th pair's later frame, relative to frame 0)
        cum_dx[k] = total x displacement from frame 0 to frame k+1 (in pixels)
        """
        n = len(fields)
        dx_steps, dy_steps = [], []
        for i in range(1, n):
            dx, dy = _fft_shift(fields[i - 1], fields[i])
            dx_steps.append(dx)
            dy_steps.append(dy)
            log.debug("Frame pair %d→%d  shift=(%.2f, %.2f) px", i - 1, i, dx, dy)

        times  = np.arange(1, n) * float(self.dt)          # minutes from frame 0
        cum_dx = np.cumsum(dx_steps, dtype=np.float64)
        cum_dy = np.cumsum(dy_steps, dtype=np.float64)

        px, py, degree, r2 = _fit_poly(times, cum_dx, cum_dy)
        # polyder gives dx/dt in px/min; multiply by dt to get px/frame
        vx_frame = np.polyval(np.polyder(px), times[-1]) * self.dt
        vy_frame = np.polyval(np.polyder(py), times[-1]) * self.dt
        log.info(
            "Velocity fit  degree=%d  R²=%.3f  "
            "vx=%.2f px/frame  vy=%.2f px/frame",
            degree, r2, vx_frame, vy_frame,
        )
        return times, cum_dx, cum_dy, px, py, degree, r2

    # ── public predict ─────────────────────────────────────────────────────────

    def predict(
        self,
        frames: list[dict],
        lat: float,
        lon: float,
        horizon_minutes: int = 60,
    ) -> dict:
        """
        Predict rainfall (mm/h) at (lat, lon) for every *timestep_minutes*
        over the next *horizon_minutes*.

        The prediction is pure spatial advection of the latest radar frame
        using a polynomial extrapolation of the measured storm velocity —
        no amplitude decay is applied.
        """
        if len(frames) < 2:
            raise ValueError("Need at least 2 radar frames")

        fields = [np.nan_to_num(f["data"], nan=0.0) for f in frames]
        latest_frame = frames[-1]
        latest_field = fields[-1]

        row, col = self._latlon_to_rc(lat, lon, latest_frame)

        times, cum_dx, cum_dy, px, py, degree, r2 = self._motion_series(fields)

        t_latest = times[-1]                          # minutes since frame 0
        d0x = float(np.polyval(px, t_latest))         # polynomial value at t_latest
        d0y = float(np.polyval(py, t_latest))

        try:
            base_ts = datetime.fromisoformat(latest_frame["timestamp"])
        except Exception:
            base_ts = datetime.now(timezone.utc)

        n_steps = horizon_minutes // self.dt
        timestamps = [base_ts.isoformat()]
        rainfall   = [float(latest_field[row, col])]

        for step in range(1, n_steps + 1):
            t_fut = t_latest + step * self.dt
            # Additional displacement from the latest frame
            ddx = float(np.polyval(px, t_fut)) - d0x
            ddy = float(np.polyval(py, t_fut)) - d0y

            # Rain that will be at (row, col) at t_fut was at
            # (row - ddy, col - ddx) in the latest frame
            src_r = row - ddy
            src_c = col - ddx

            val = float(
                cv2.getRectSubPix(
                    latest_field.astype(np.float32),
                    (1, 1),
                    (float(src_c), float(src_r)),
                )[0, 0]
            )

            timestamps.append(
                (base_ts + timedelta(minutes=self.dt * step)).isoformat()
            )
            rainfall.append(max(0.0, val))

        total_mm = sum(r * (self.dt / 60.0) for r in rainfall[1:])

        return {
            "timestamps":            timestamps,
            "rainfall_mm_h":         [round(r, 3) for r in rainfall],
            "total_accumulation_mm": round(total_mm, 2),
            "peak_rate_mm_h":        round(max(rainfall), 2),
            "location":              {"lat": lat, "lon": lon},
            "grid_cell":             {"row": row, "col": col},
            "horizon_minutes":       horizon_minutes,
            "velocity_fit":          {"degree": degree, "r2": round(r2, 3)},
            "demo_mode":             latest_frame.get("_demo", False),
        }

    def forecast_fields(
        self,
        frames: list[dict],
        horizon_minutes: int = 60,
    ) -> list[np.ndarray]:
        """
        Return spatially advected forecast fields for every timestep.
        Used by build_widget.py to render forecast map overlays.
        """
        if len(frames) < 2:
            return []

        fields = [np.nan_to_num(f["data"], nan=0.0) for f in frames]
        times, _, _, px, py, degree, r2 = self._motion_series(fields)
        t_latest = times[-1]
        d0x = float(np.polyval(px, t_latest))
        d0y = float(np.polyval(py, t_latest))
        latest = fields[-1]

        n_steps = horizon_minutes // self.dt
        out = []
        for step in range(1, n_steps + 1):
            t_fut = t_latest + step * self.dt
            ddx = float(np.polyval(px, t_fut)) - d0x
            ddy = float(np.polyval(py, t_fut)) - d0y
            out.append(_advect(latest, ddx, ddy))

        log.info("Forecast fields: degree=%d R²=%.3f", degree, r2)
        return out

    # ── overlay helper ─────────────────────────────────────────────────────────

    def frame_to_overlay(self, frame: dict, smooth_sigma: float = 1.5) -> tuple[str, list]:
        rain = np.nan_to_num(frame["data"], nan=0.0)
        if smooth_sigma > 0:
            rain = cv2.GaussianBlur(rain.astype(np.float32),
                                    ksize=(0, 0), sigmaX=smooth_sigma)
        rgba = _to_rgba(rain)
        img  = Image.fromarray(rgba, mode="RGBA")
        buf  = BytesIO()
        img.save(buf, format="PNG")
        b64  = base64.b64encode(buf.getvalue()).decode()

        south = min(frame["LL_lat"], frame["LR_lat"])
        north = max(frame["UL_lat"], frame["UR_lat"])
        west  = min(frame["LL_lon"], frame["UL_lon"])
        east  = max(frame["LR_lon"], frame["UR_lon"])
        return b64, [[south, west], [north, east]]
