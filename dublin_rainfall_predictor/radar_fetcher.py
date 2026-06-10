"""
Fetches Met Éireann composite radar data in ODIM HDF5 format.

Primary source: https://opendata.met.ie/radar/near-realtime
Files are composite CAPPI/PCAPPI products at 1 km resolution, 5-min cadence.
Fall-back: deterministic synthetic frames so the UI always has data.
"""
from __future__ import annotations

import io
import logging
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import h5py
import httpx
import numpy as np

log = logging.getLogger(__name__)

_BASE = "https://opendata.met.ie"
_LISTING = f"{_BASE}/radar/near-realtime"
_COMP_RE = re.compile(r"COMP|PCAPPI|composite", re.IGNORECASE)

# Default grid specification for Met Éireann composite radar
# (read dynamically from HDF5 /where; these are used only when parsing fails)
_DEFAULT_GRID = dict(
    projdef=(
        "+proj=lcc +lat_0=53.5 +lon_0=-8.0 "
        "+lat_1=53.5 +lat_2=53.5 "
        "+x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
    ),
    xsize=500, ysize=500,
    xscale=1000.0, yscale=1000.0,
    LL_lon=-11.65, LL_lat=48.85,
    UL_lon=-12.50, UL_lat=56.15,
    UR_lon=-1.50,  UR_lat=56.15,
    LR_lon=-2.35,  LR_lat=48.85,
)


class RadarFetcher:
    """Downloads and parses Met Éireann composite radar HDF5 frames."""

    def __init__(self, cache_dir: str = ".radar_cache", timeout: int = 30):
        self._cache = Path(cache_dir)
        self._cache.mkdir(parents=True, exist_ok=True)
        self._timeout = timeout

    # ------------------------------------------------------------------ fetch

    async def _list_remote(self) -> list[dict]:
        """Return the file listing from the Met Éireann open data portal."""
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            r = await client.get(_LISTING)
            r.raise_for_status()
            payload = r.json()
            # Portal may return a list of dicts or a dict with 'results' key
            if isinstance(payload, list):
                return payload
            return payload.get("results", payload.get("files", []))

    async def _download(self, url: str) -> bytes:
        cached = self._cache / url.rsplit("/", 1)[-1]
        if cached.exists():
            log.debug("Cache hit: %s", cached.name)
            return cached.read_bytes()
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            r = await client.get(url)
            r.raise_for_status()
            data = r.content
        cached.write_bytes(data)
        return data

    # ------------------------------------------------------------------ parse

    @staticmethod
    def _parse_hdf5(raw: bytes) -> dict | None:
        """Parse an ODIM HDF5 composite file into a frame dict."""
        try:
            with h5py.File(io.BytesIO(raw), "r") as f:
                # --- timestamp ---
                what = f["/what"]
                date_s = what.attrs["date"].decode()
                time_s = what.attrs["time"].decode()
                ts = datetime.strptime(
                    date_s + time_s, "%Y%m%d%H%M%S"
                ).replace(tzinfo=timezone.utc)

                # --- grid geometry from /where ---
                where = f["/where"]

                def _attr(key, default):
                    v = where.attrs.get(key, default)
                    return v.decode() if isinstance(v, bytes) else float(v)

                grid = dict(
                    projdef=_attr("projdef", _DEFAULT_GRID["projdef"]),
                    xsize=int(where.attrs.get("xsize", _DEFAULT_GRID["xsize"])),
                    ysize=int(where.attrs.get("ysize", _DEFAULT_GRID["ysize"])),
                    xscale=float(where.attrs.get("xscale", _DEFAULT_GRID["xscale"])),
                    yscale=float(where.attrs.get("yscale", _DEFAULT_GRID["yscale"])),
                    LL_lon=float(where.attrs.get("LL_lon", _DEFAULT_GRID["LL_lon"])),
                    LL_lat=float(where.attrs.get("LL_lat", _DEFAULT_GRID["LL_lat"])),
                    UL_lon=float(where.attrs.get("UL_lon", _DEFAULT_GRID["UL_lon"])),
                    UL_lat=float(where.attrs.get("UL_lat", _DEFAULT_GRID["UL_lat"])),
                    UR_lon=float(where.attrs.get("UR_lon", _DEFAULT_GRID["UR_lon"])),
                    UR_lat=float(where.attrs.get("UR_lat", _DEFAULT_GRID["UR_lat"])),
                    LR_lon=float(where.attrs.get("LR_lon", _DEFAULT_GRID["LR_lon"])),
                    LR_lat=float(where.attrs.get("LR_lat", _DEFAULT_GRID["LR_lat"])),
                )

                # --- find precipitation dataset (RATE preferred, DBZH fallback) ---
                data_arr = gain = offset = nodata = undetect = None
                priority = {"RATE": 0, "RR": 1, "DBZH": 2}
                best_prio = 99

                for dk in sorted(f.keys()):
                    if not dk.startswith("dataset"):
                        continue
                    dset = f[dk]
                    for sk in sorted(dset.keys()):
                        if not sk.startswith("data"):
                            continue
                        try:
                            dw = dset[sk]["what"].attrs
                            qty = dw.get("quantity", b"").decode()
                            prio = priority.get(qty, 50)
                            if prio < best_prio:
                                best_prio = prio
                                gain = float(dw.get("gain", 1.0))
                                offset = float(dw.get("offset", 0.0))
                                nodata = float(dw.get("nodata", 255.0))
                                undetect = float(dw.get("undetect", 0.0))
                                data_arr = dset[sk]["data"][:]
                        except Exception:
                            continue

                if data_arr is None:
                    log.warning("No usable dataset found in HDF5")
                    return None

                # --- decode to mm/h ---
                raw_f = data_arr.astype(np.float32)
                mask_nd = raw_f == nodata
                mask_un = raw_f == undetect
                precip = raw_f * gain + offset
                precip[mask_nd] = np.nan
                precip[mask_un] = 0.0
                np.clip(precip, 0.0, None, out=precip)

                # If quantity was DBZH, convert to rain rate via Z-R relation
                # Marshall-Palmer: Z = 200 * R^1.6  →  R = (Z/200)^(1/1.6)
                if best_prio == 2:  # DBZH
                    Z = 10.0 ** (precip / 10.0)
                    precip = (Z / 200.0) ** (1.0 / 1.6)
                    np.clip(precip, 0.0, None, out=precip)

                return {"timestamp": ts.isoformat(), "data": precip, **grid}

        except Exception as exc:
            log.error("HDF5 parse error: %s", exc)
            return None

    # ------------------------------------------------------------------ public

    async def get_recent_frames(self, n: int = 6) -> list[dict]:
        """Return the *n* most recent composite radar frames, oldest-first."""
        try:
            listing = await self._list_remote()
        except Exception as exc:
            log.warning("Listing failed (%s); using demo frames", exc)
            return self._demo_frames(n)

        # Prefer composite files; fall back to all files
        files = [f for f in listing if _COMP_RE.search(str(f))]
        if not files:
            files = listing

        # Sort by timestamp / name, newest first, then take n
        def _sort_key(f):
            return f.get("timestamp") or f.get("modified") or f.get("name", "")

        files = sorted(files, key=_sort_key, reverse=True)[:n]
        files.reverse()  # oldest → newest

        frames: list[dict] = []
        for entry in files:
            url = (
                entry.get("url")
                or entry.get("download_url")
                or f"{_LISTING}/{entry['name']}"
            )
            try:
                raw = await self._download(url)
                frame = self._parse_hdf5(raw)
                if frame:
                    frames.append(frame)
            except Exception as exc:
                log.warning("Skipping %s: %s", url, exc)

        if not frames:
            log.warning("All downloads failed; using demo frames")
            return self._demo_frames(n)

        return frames

    # -------------------------------------------------------------- demo data

    @staticmethod
    def _demo_frames(n: int) -> list[dict]:
        """Synthetic frames — two Gaussian rain cells drifting NE over Dublin."""
        log.warning("Running on DEMO radar data (Met Éireann API unavailable)")
        base = datetime.now(timezone.utc).replace(second=0, microsecond=0)
        base -= timedelta(minutes=base.minute % 5)  # snap to 5-min boundary

        grid_meta = dict(_DEFAULT_GRID)  # copy
        size_x, size_y = grid_meta["xsize"], grid_meta["ysize"]

        frames = []
        for i in range(n):
            t = base - timedelta(minutes=5 * (n - 1 - i))
            rng = np.random.default_rng(42 + i)  # reproducible per frame

            data = np.zeros((size_y, size_x), dtype=np.float32)
            Y, X = np.ogrid[:size_y, :size_x]

            # Primary cell drifting NE at ~40 km/h
            cx1, cy1 = 270 + i * 2, 240 - i * 1
            d1 = np.sqrt((X - cx1) ** 2 + (Y - cy1) ** 2)
            data += np.exp(-(d1 ** 2) / (25 ** 2)) * 8.0  # peak 8 mm/h

            # Secondary lighter cell
            cx2, cy2 = 230 + i * 3, 270 - i * 2
            d2 = np.sqrt((X - cx2) ** 2 + (Y - cy2) ** 2)
            data += np.exp(-(d2 ** 2) / (40 ** 2)) * 2.0  # peak 2 mm/h

            # Background drizzle
            data += rng.uniform(0, 0.2, data.shape).astype(np.float32)
            np.clip(data, 0.0, None, out=data)

            frames.append({"timestamp": t.isoformat(), "data": data, **grid_meta})

        return frames
