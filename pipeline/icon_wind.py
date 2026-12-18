#!/usr/bin/env python3
"""ICON-EU wind and weather data for roarz, edged with ICON global (DWD open data → PNG textures).

Runs in GitHub Actions (.github/workflows/wind.yml); .github/scripts/ftp-wind.sh uploads the result. The roarz app
(public/js/wind/ in the app repository) decodes it – keep both sides in step when the format changes.

Source: https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p/{VAR}/r/{YYYY-MM-DDTHH:MM}/s/PT{step:03d}H00M.grib2
        (since December 2026; CCSDS-packed GRIB2 on the native ICON triangular grid, about 770,000 cells; the cell
        centres come from CLAT/CLON of the same run, the land fraction from FR_LAND)
        https://opendata.dwd.de/weather/nwp/v1/m/icon/p/… (ICON global, same layout, about 13 km, 2,949,120 cells)

Every field is interpolated linearly (Delaunay triangulation of the cell centres, barycentric weights computed once
per run) onto the regular grid the app expects: 0.0625°, 1377 × 657 points, lon −23.5…62.5, lat 29.5…70.5 (TARGET_GRID,
the grid of DWD's former regular lat-lon files – the output format did not change).

Area (AREA): lon −30…62.5, lat 29.5…75 on the same 0.0625° points – all of Iceland and the North Cape, which lie beyond
TARGET_GRID. ICON global fills what lies outside TARGET_GRID (linear interpolation as above) and fades into ICON-EU
over BLEND grid points inside its west and north edge. ICON global: the same or an earlier complete run, steps shifted
by the difference. Without one, the run is published on TARGET_GRID alone (meta.json always carries the grid).

Output (one folder per model run):
  {out}/{run}/map/step_000.png … step_048.png     map texture, downsampled: R = u, G = v, B = gust
  {out}/{run}/tiles/{tileId}/wind_{step}.png       full resolution, 128 × 128 points: R = u, G = v, B = gust
  {out}/{run}/tiles/{tileId}/weather_{step}.png    R = t_2m, G = precipitation (mm/h), B = cloud cover, A = pmsl
  {out}/{run}/meta.json                            run, steps, grid, value ranges, tile index, attribution
  {out}/latest.json                                points to the run folder – written last, only on success

Byte b of a channel stands for  min + b / 255 · (max − min)  (ranges in ENCODING, also in meta.json). Row 0 is
the northernmost row. Tiles without any land point (DWD land fraction FR_LAND) are left out.

Rules: only a run whose files for ALL variables and ALL steps exist is processed; a newer run is published,
otherwise nothing happens (the published data stays as it is). Any download or decoding error aborts the run with
a non-zero exit code before latest.json is written. If there is nothing newer to publish and the published run is
older than MAX_PUBLISHED_AGE_H, the script fails too, so that a changed source does not go unnoticed.

Usage: python pipeline/icon_wind.py --out build/wind [--published latest.json] [--run YYYYMMDDHH]
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

BASE_URL = 'https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p'
FILE_TEMPLATE = 'PT{step:03d}H00M.grib2'
CONSTANT_FILE = FILE_TEMPLATE.format(step=0)  # time-invariant fields (CLAT, CLON, FR_LAND) exist as step 0 of each run
GLOBAL_BASE_URL = 'https://opendata.dwd.de/weather/nwp/v1/m/icon/p'  # ICON global, same layout as BASE_URL

# DWD parameter name → our name. Map + stands: u, v, gust. Stands only: the rest.
VARIABLES = {
    'U_10M': 'u',
    'V_10M': 'v',
    'VMAX_10M': 'gust',
    'T_2M': 't2m',
    'TOT_PREC': 'tot_prec',
    'CLCT': 'clct',
    'PMSL': 'pmsl',
}

MAX_STEP = 48  # hourly steps 0…48
RUN_INTERVAL_H = 3  # ICON-EU runs at 00, 03, …, 21 UTC
LOOKBACK_RUNS = 8  # DWD keeps about one day of runs
MAX_PUBLISHED_AGE_H = 12  # nothing newer and the published run older than this → fail (normally at most ≈ 8 h)
GLOBAL_RUN_INTERVAL_H = 6  # ICON global runs at 00, 06, 12, 18 UTC, hourly steps up to 78
GLOBAL_LOOKBACK_RUNS = 3
BLEND = 16  # grid points (1°) inside the ICON-EU edge over which ICON global fades into ICON-EU
DOWNSAMPLE = 2  # map texture: every 2nd grid point
TILE_SIZE = 128  # stand tiles: grid points per side

# Fixed value ranges of the 8-bit encoding: name → (min, max, unit).
ENCODING = {
    'u': (-30.0, 30.0, 'm/s'),
    'v': (-30.0, 30.0, 'm/s'),
    'gust': (0.0, 40.0, 'm/s'),
    't2m': (-40.0, 45.0, '°C'),
    'precip': (0.0, 20.0, 'mm/h'),
    'clct': (0.0, 100.0, '%'),
    'pmsl': (950.0, 1050.0, 'hPa'),
}
WIND_CHANNELS = ('u', 'v', 'gust')  # R, G, B
WEATHER_CHANNELS = ('t2m', 'precip', 'clct', 'pmsl')  # R, G, B, A

ATTRIBUTION = {
    'en': 'Based on data from Deutscher Wetterdienst (DWD), ICON-EU, gridded data reproduced graphically. Licence: CC BY 4.0',
    'de': 'Datenbasis: Deutscher Wetterdienst (DWD), ICON-EU, Rasterdaten bildlich wiedergegeben. Lizenz: CC BY 4.0',
}
ATTRIBUTION_GLOBAL = {
    'en': 'Based on data from Deutscher Wetterdienst (DWD), ICON-EU and ICON, gridded data reproduced graphically. Licence: CC BY 4.0',
    'de': 'Datenbasis: Deutscher Wetterdienst (DWD), ICON-EU und ICON, Rasterdaten bildlich wiedergegeben. Lizenz: CC BY 4.0',
}

HTTP_TIMEOUT = 60
HTTP_RETRIES = 4
DOWNLOAD_WORKERS = 8
USER_AGENT = 'roarz.net wind pipeline (https://github.com/Stiggi/roarz-wind)'


class PipelineError(RuntimeError):
    """Data missing or not decodable – the run must not be published."""


# ---------------------------------------------------------------------------------------------- encoding


def encode(values: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Physical values → bytes (linear, rounded, clipped to the range)."""
    scaled = (np.asarray(values, dtype=np.float64) - lo) / (hi - lo) * 255.0
    return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)


def decode(byte_values: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Bytes → physical values (inverse of encode, as done in the browser)."""
    return lo + np.asarray(byte_values, dtype=np.float64) / 255.0 * (hi - lo)


def encode_channels(fields: dict[str, np.ndarray], names: Iterable[str]) -> np.ndarray:
    """Stack the encoded fields as image channels (H × W × len(names))."""
    return np.dstack([encode(fields[n], *ENCODING[n][:2]) for n in names])


def png_bytes(pixels: np.ndarray) -> bytes:
    from PIL import Image  # imported lazily: the tests of the pure functions need no Pillow import time

    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(pixels)).save(buf, 'PNG', compress_level=9)
    return buf.getvalue()


def deaccumulate(accum: np.ndarray, prev_accum: np.ndarray | None) -> np.ndarray:
    """tot_prec is accumulated since the run start (kg/m² = mm): amount of the last hour, never negative."""
    if prev_accum is None:
        return np.zeros_like(accum, dtype=np.float64)
    return np.maximum(np.asarray(accum, dtype=np.float64) - prev_accum, 0.0)


def physical(raw: dict[str, np.ndarray], prev_accum: np.ndarray | None) -> dict[str, np.ndarray]:
    """DWD fields (keys of VARIABLES) → the values we encode: °C, mm in the last hour, hPa."""
    return {
        'u': raw['u'],
        'v': raw['v'],
        'gust': raw['gust'],
        't2m': raw['t2m'] - 273.15,
        'precip': deaccumulate(raw['tot_prec'], prev_accum),
        'clct': raw['clct'],
        'pmsl': raw['pmsl'] / 100.0,
    }


# ---------------------------------------------------------------------------------------------- grid & tiles


@dataclass(frozen=True)
class Grid:
    west: float
    north: float
    dlon: float
    dlat: float
    width: int
    height: int

    @property
    def east(self) -> float:
        return self.west + (self.width - 1) * self.dlon

    @property
    def south(self) -> float:
        return self.north - (self.height - 1) * self.dlat

    def bbox(self, x0: int, y0: int, w: int, h: int) -> dict:
        """Bounds of grid points [x0, x0+w) × [y0, y0+h) (point centres), rounded for JSON."""
        r = lambda v: round(v, 6)  # noqa: E731
        return {
            'west': r(self.west + x0 * self.dlon),
            'east': r(self.west + (x0 + w - 1) * self.dlon),
            'north': r(self.north - y0 * self.dlat),
            'south': r(self.north - (y0 + h - 1) * self.dlat),
        }

    def as_json(self) -> dict:
        return {'width': self.width, 'height': self.height, 'dlon': self.dlon, 'dlat': self.dlat, **self.bbox(0, 0, self.width, self.height)}


TARGET_GRID = Grid(west=-23.5, north=70.5, dlon=0.0625, dlat=0.0625, width=1377, height=657)


def grid_points(grid: Grid) -> tuple[np.ndarray, np.ndarray]:
    """Latitudes and longitudes of all grid points (H × W each, row 0 = north)."""
    lon = grid.west + grid.dlon * np.arange(grid.width)
    lat = grid.north - grid.dlat * np.arange(grid.height)
    glon, glat = np.meshgrid(lon, lat)
    return glat, glon


@dataclass(frozen=True)
class Remap:
    """Linear interpolation from scattered source points (ICON cells) onto a regular grid."""

    grid: Grid
    vertices: np.ndarray  # (H·W, 3) source indices of the enclosing triangle
    weights: np.ndarray  # (H·W, 3) barycentric weights, summing to 1
    sources: int  # number of source points the remap was built for

    def apply(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        if values.shape != (self.sources,):
            raise PipelineError(f'field has {values.size} points, the grid {self.sources}')
        out = np.einsum('ij,ij->i', values[self.vertices], self.weights)
        return out.reshape(self.grid.height, self.grid.width)


def plane(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Roughly equal-area plane (x = lon · cos lat, y = lat) for the triangulation: no long thin triangles in the north."""
    lat = np.asarray(lat, dtype=np.float64)
    return np.column_stack([np.asarray(lon, dtype=np.float64).ravel() * np.cos(np.radians(lat.ravel())), lat.ravel()])


def barycentric(lat: np.ndarray, lon: np.ndarray, qlat: np.ndarray, qlon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Source indices (n, 3) and barycentric weights (n, 3) of the points qlat/qlon in the Delaunay triangulation of
    the source points lat/lon. Points outside the triangulation take the nearest source point."""
    from scipy.spatial import Delaunay, cKDTree  # lazily: only the build needs SciPy

    lat, lon = np.asarray(lat, dtype=np.float64).ravel(), np.asarray(lon, dtype=np.float64).ravel()
    if lat.shape != lon.shape or lat.size < 3:
        raise PipelineError('grid coordinates CLAT/CLON do not match')
    lon = np.where(lon > 180, lon - 360, lon)
    tri = Delaunay(plane(lat, lon))
    q = plane(qlat, qlon)
    simplex = tri.find_simplex(q)
    inside = simplex >= 0
    t = tri.transform[simplex[inside]]
    b = np.einsum('nij,nj->ni', t[:, :2], q[inside] - t[:, 2])
    vertices = np.zeros((q.shape[0], 3), dtype=np.int64)
    weights = np.zeros((q.shape[0], 3), dtype=np.float64)
    vertices[inside] = tri.simplices[simplex[inside]]
    weights[inside] = np.column_stack([b, 1.0 - b.sum(axis=1)])
    if not inside.all():
        _, nearest = cKDTree(plane(lat, lon)).query(q[~inside])
        vertices[~inside] = nearest[:, None]
        weights[~inside] = (1.0, 0.0, 0.0)
        print(f'  {int((~inside).sum())} grid points outside the model domain – nearest cell used.')
    return vertices, np.clip(weights, 0.0, 1.0)


def build_remap(lat: np.ndarray, lon: np.ndarray, grid: Grid) -> Remap:
    """Barycentric weights of every grid point in the Delaunay triangulation of the source points.

    Grid points outside the triangulation (only possible at the edge of the domain) take the nearest source point.
    """
    glat, glon = grid_points(grid)
    vertices, weights = barycentric(lat, lon, glat, glon)
    return Remap(grid, vertices, weights, np.asarray(lat).size)


def downsampled(grid: Grid, factor: int) -> Grid:
    return Grid(grid.west, grid.north, grid.dlon * factor, grid.dlat * factor, (grid.width - 1) // factor + 1, (grid.height - 1) // factor + 1)


# Published area: TARGET_GRID (ICON-EU) plus a ring of ICON global in the west (Iceland) and north (North Cape).
AREA = Grid(west=-30.0, north=75.0, dlon=0.0625, dlat=0.0625, width=1481, height=729)


def eu_weights(area: Grid, x0: int, y0: int, width: int, height: int, blend: int) -> np.ndarray:
    """Weight of ICON-EU per point of `area` (ICON-EU = width × height points from x0, y0): 0 outside, rising from 0 at
    an edge that borders the ring to 1 at `blend` points inside; edges on the area's own edge are not faded."""
    yy, xx = np.mgrid[0 : area.height, 0 : area.width]
    inside = (xx >= x0) & (xx < x0 + width) & (yy >= y0) & (yy < y0 + height)
    d = np.full(xx.shape, np.inf)
    if x0 > 0:
        d = np.minimum(d, xx - x0)
    if y0 > 0:
        d = np.minimum(d, yy - y0)
    if x0 + width < area.width:
        d = np.minimum(d, x0 + width - 1 - xx)
    if y0 + height < area.height:
        d = np.minimum(d, y0 + height - 1 - yy)
    return np.where(inside, np.clip(d / blend, 0.0, 1.0), 0.0)


@dataclass(frozen=True)
class Composite:
    """ICON-EU on `eu` inside `area` (from x0, y0) and ICON global on the points `targets` (flat indices) where the
    ICON-EU weight is below 1, interpolated linearly from the ICON global cells `vertices` with `weights`."""

    area: Grid
    eu: Grid
    x0: int
    y0: int
    targets: np.ndarray
    eu_weight: np.ndarray
    vertices: np.ndarray
    weights: np.ndarray
    sources: int  # number of ICON global cells

    def interpolate(self, values: np.ndarray) -> np.ndarray:
        """ICON global field (one value per cell) → values at the targets."""
        values = np.asarray(values, dtype=np.float64)
        if values.shape != (self.sources,):
            raise PipelineError(f'ICON global field has {values.size} points, the grid {self.sources}')
        return np.einsum('ij,ij->i', values[self.vertices], self.weights)

    def compose(self, eu: np.ndarray, ring: np.ndarray) -> np.ndarray:
        """ICON-EU field (eu grid) + interpolated ICON global values (targets) → field of the area."""
        out = np.zeros((self.area.height, self.area.width))
        out[self.y0 : self.y0 + self.eu.height, self.x0 : self.x0 + self.eu.width] = eu
        flat = out.reshape(-1)
        w = self.eu_weight
        flat[self.targets] = w * flat[self.targets] + (1.0 - w) * ring
        return out


def composite(area: Grid, eu: Grid, clat: np.ndarray, clon: np.ndarray, blend: int = BLEND) -> Composite:
    """Where ICON-EU sits in `area` and how ICON global (cell centres clat/clon, degrees) fills the rest."""
    fx, fy = (eu.west - area.west) / area.dlon, (area.north - eu.north) / area.dlat
    x0, y0 = round(fx), round(fy)
    if (
        abs(eu.dlon - area.dlon) > 1e-9
        or abs(eu.dlat - area.dlat) > 1e-9
        or abs(fx - x0) > 1e-6
        or abs(fy - y0) > 1e-6
        or x0 < 0
        or y0 < 0
        or x0 + eu.width > area.width
        or y0 + eu.height > area.height
    ):
        raise PipelineError(f'ICON-EU grid {eu} does not lie on the points of the area {area}')
    weights = eu_weights(area, x0, y0, eu.width, eu.height, blend)
    targets = np.flatnonzero(weights < 1.0)
    ty, tx = np.divmod(targets, area.width)
    clat, clon = np.asarray(clat, dtype=np.float64).ravel(), np.asarray(clon, dtype=np.float64).ravel()
    lon = np.where(clon > 180, clon - 360, clon)
    # Only cells near the area go into the triangulation (an ICON global cell is about 0.12° across).
    pool = np.flatnonzero((clat >= area.south - 2) & (clat <= area.north + 2) & (lon >= area.west - 6) & (lon <= area.east + 6))
    if pool.size < 3:
        raise PipelineError('ICON global grid does not cover the area')
    vertices, cell_weights = barycentric(clat[pool], lon[pool], area.north - ty * area.dlat, area.west + tx * area.dlon)
    return Composite(area, eu, x0, y0, targets, weights.reshape(-1)[targets], pool[vertices], cell_weights, clat.size)


def tile_id(ty: int, tx: int) -> str:
    return f'{ty}_{tx}'


def tile_layout(grid: Grid, size: int, land: np.ndarray | None) -> dict[str, dict]:
    """Tile index: id → {x0, y0, width, height, west, east, north, south}. Tiles without land are skipped."""
    index = {}
    for ty in range(math.ceil(grid.height / size)):
        for tx in range(math.ceil(grid.width / size)):
            x0, y0 = tx * size, ty * size
            w, h = min(size, grid.width - x0), min(size, grid.height - y0)
            if land is not None and not np.any(land[y0 : y0 + h, x0 : x0 + w] > 0):
                continue
            index[tile_id(ty, tx)] = {'x0': x0, 'y0': y0, 'width': w, 'height': h, **grid.bbox(x0, y0, w, h)}
    return index


def tile_lookup(meta: dict, lat: float, lon: float) -> tuple[str, int, int] | None:
    """Tile id and pixel (x, y) of the grid point nearest to lat/lon, or None (outside / sea tile)."""
    g = meta['grid']
    gx = round((lon - g['west']) / g['dlon'])
    gy = round((g['north'] - lat) / g['dlat'])
    if not (0 <= gx < g['width'] and 0 <= gy < g['height']):
        return None
    size = meta['tiles']['size']
    tid = tile_id(gy // size, gx // size)
    if tid not in meta['tiles']['index']:
        return None
    return tid, gx % size, gy % size


# ---------------------------------------------------------------------------------------------- run selection


def run_name(run: datetime) -> str:
    return run.strftime('%Y%m%d%H')


def parse_run(name: str) -> datetime:
    return datetime.strptime(name, '%Y%m%d%H').replace(tzinfo=timezone.utc)


def candidate_runs(now: datetime, count: int = LOOKBACK_RUNS) -> list[datetime]:
    """The last `count` run times up to `now`, newest first."""
    now = now.astimezone(timezone.utc)
    latest = now.replace(minute=0, second=0, microsecond=0, hour=now.hour - now.hour % RUN_INTERVAL_H)
    return [latest - timedelta(hours=RUN_INTERVAL_H * i) for i in range(count)]


def run_dir_url(param: str, run: datetime, base: str = BASE_URL) -> str:
    """DWD folder of one parameter and run, e.g. …/U_10M/r/2026-12-18T15%3A00/s/"""
    return f"{base}/{param}/r/{urllib.parse.quote(run.strftime('%Y-%m-%dT%H:%M'), safe='')}/s/"


def file_url(param: str, run: datetime, step: int, base: str = BASE_URL) -> str:
    return run_dir_url(param, run, base) + FILE_TEMPLATE.format(step=step)


def required_files(run: datetime, max_step: int = MAX_STEP) -> dict[str, list[str]]:
    """DWD parameter → file names that must all exist for the run (CLAT/CLON: the grid, needed for everything)."""
    files = {p: [FILE_TEMPLATE.format(step=s) for s in range(max_step + 1)] for p in VARIABLES}
    return {**files, 'CLAT': [CONSTANT_FILE], 'CLON': [CONSTANT_FILE]}


def files_complete(label: str, base: str, run: datetime, files: dict[str, list[str]], listing: Callable[[str], set[str]]) -> bool:
    """True if every parameter has all its files. `listing(dir_url)` returns the file names in a DWD directory."""
    for directory, names in files.items():
        available = listing(run_dir_url(directory, run, base))
        missing = [f for f in names if f not in available]
        if missing:
            print(f'  {label} {run_name(run)}: {directory} incomplete ({len(missing)} of {len(names)} files missing)')
            return False
    return True


def run_complete(run: datetime, listing: Callable[[str], set[str]], max_step: int = MAX_STEP) -> bool:
    """True if every ICON-EU variable has every step (and the grid coordinates exist)."""
    return files_complete('ICON-EU', BASE_URL, run, required_files(run, max_step), listing)


def global_candidates(run: datetime, count: int = GLOBAL_LOOKBACK_RUNS) -> list[tuple[datetime, int]]:
    """ICON global runs that can edge the ICON-EU run `run`: (run, step offset in hours), newest first."""
    first = run.replace(hour=run.hour - run.hour % GLOBAL_RUN_INTERVAL_H)
    runs = [first - timedelta(hours=GLOBAL_RUN_INTERVAL_H * i) for i in range(count)]
    return [(g, int((run - g).total_seconds()) // 3600) for g in runs]


def global_step(param: str, step: int) -> int:
    """ICON global file for a step: VMAX_10M (gust, maximum of the last hour) has no step 0 – take step 1."""
    return max(step, 1) if param == 'VMAX_10M' else step


def global_files(offset: int, max_step: int = MAX_STEP) -> dict[str, list[str]]:
    """DWD parameter → ICON global file names needed for steps offset … offset + max_step, plus the grid files."""
    files = {p: sorted({FILE_TEMPLATE.format(step=global_step(p, offset + s)) for s in range(max_step + 1)}) for p in VARIABLES}
    return {**files, 'CLAT': [CONSTANT_FILE], 'CLON': [CONSTANT_FILE], 'FR_LAND': [CONSTANT_FILE]}


def select_global(run: datetime, listing: Callable[[str], set[str]], max_step: int = MAX_STEP) -> tuple[datetime, int] | None:
    """Newest complete ICON global run for the ICON-EU run `run` as (run, step offset), or None."""
    for g, offset in global_candidates(run):
        if files_complete('ICON', GLOBAL_BASE_URL, g, global_files(offset, max_step), listing):
            return g, offset
    return None


def select_run(candidates: list[datetime], listing: Callable[[str], set[str]], published: str | None, max_step: int = MAX_STEP) -> datetime | None:
    """Newest complete run, or None if there is none or it is not newer than the published one."""
    for run in candidates:
        if published and run_name(run) <= published:
            print(f'No complete run newer than the published {published}.')
            return None
        if run_complete(run, listing, max_step):
            return run
    print('No complete run found.')
    return None


# ---------------------------------------------------------------------------------------------- network


def http_get(url: str) -> bytes:
    last: Exception | None = None
    for attempt in range(HTTP_RETRIES):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
            with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as res:
                return res.read()
        except urllib.error.HTTPError as err:
            if err.code == 404:
                raise PipelineError(f'not found: {url}') from err
            last = err
        except (urllib.error.URLError, TimeoutError, ConnectionError) as err:
            last = err
        time.sleep(2**attempt)
    raise PipelineError(f'download failed: {url}: {last}')


_listing_cache: dict[str, set[str]] = {}


def dwd_listing(url: str) -> set[str]:
    """File names of an Apache-style directory listing (cached per run of the script)."""
    if url not in _listing_cache:
        try:
            html = http_get(url).decode('utf-8', 'replace')
        except PipelineError:
            html = ''
        _listing_cache[url] = set(re.findall(r'href="([^"/?]+\.grib2)"', html))
    return _listing_cache[url]


# ---------------------------------------------------------------------------------------------- GRIB


@dataclass
class Field:
    values: np.ndarray  # one value per ICON cell (1-D, float64)
    grid: str  # uuidOfHGrid – all fields of a run must be on the grid of CLAT/CLON
    run: str  # YYYYMMDDHH from dataDate/dataTime
    step: int  # end step in hours


def decode_grib(data: bytes) -> Field:
    """Decode one GRIB2 message on the native ICON grid (unstructured_grid) with ecCodes."""
    import eccodes  # lazily: the unit tests do not need ecCodes

    try:
        h = eccodes.codes_new_from_message(data)
    except Exception as err:
        raise PipelineError(f'GRIB: {err}') from err
    try:
        if eccodes.codes_get(h, 'gridType') != 'unstructured_grid':
            raise PipelineError(f"unexpected grid type {eccodes.codes_get(h, 'gridType')}")
        grid = eccodes.codes_get_string(h, 'uuidOfHGrid')
        values = eccodes.codes_get_values(h).astype(np.float64)
        if eccodes.codes_get(h, 'bitmapPresent'):
            values[values == eccodes.codes_get_double(h, 'missingValue')] = np.nan
        run = f"{eccodes.codes_get(h, 'dataDate'):08d}{eccodes.codes_get(h, 'dataTime') // 100:02d}"
        eccodes.codes_set(h, 'stepUnits', 'h')
        step = eccodes.codes_get_long(h, 'endStep')
    except PipelineError:
        raise
    except Exception as err:  # ecCodes raises its own exception types
        raise PipelineError(f'GRIB: {err}') from err
    finally:
        eccodes.codes_release(h)
    if not np.all(np.isfinite(values)):
        raise PipelineError('missing values in field')
    return Field(values, grid, run, step)


# ---------------------------------------------------------------------------------------------- build


@dataclass
class Stats:
    downloaded_bytes: int = 0
    downloaded_files: int = 0
    written_bytes: int = 0
    written_files: int = 0

    def write(self, path: Path, data: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        self.written_bytes += len(data)
        self.written_files += 1


def build_run(
    run: datetime,
    out: Path,
    *,
    previous: str | None = None,
    fetch: Callable[[str], bytes] = http_get,
    decoder: Callable[[bytes], Field] = decode_grib,
    grid: Grid = TARGET_GRID,
    global_run: tuple[datetime, int] | None = None,
    area: Grid = AREA,
    blend: int = BLEND,
    max_step: int = MAX_STEP,
    factor: int = DOWNSAMPLE,
    tile_size: int = TILE_SIZE,
    workers: int = DOWNLOAD_WORKERS,
) -> Stats:
    """Download, decode and encode one run into {out}/{run}/, then write {out}/latest.json.

    ICON-EU goes onto `grid`. With `global_run` = (ICON global run, step offset) the output covers `area` instead, ICON
    global filling what lies outside `grid`. The run is assembled in a temporary folder and renamed when complete; on
    any error nothing of it is left in {out} and latest.json is not touched.
    """
    name = run_name(run)
    stats = Stats()
    tmp = out / f'.tmp-{name}'
    final = out / name
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        coords = {}
        for param in ('CLAT', 'CLON'):
            try:
                coords[param] = decoder(fetch(file_url(param, run, 0)))
            except Exception as err:
                raise PipelineError(f'{param}: grid coordinates not available: {err}') from err
        if coords['CLAT'].grid != coords['CLON'].grid:
            raise PipelineError('CLAT and CLON are on different grids')
        source_grid = coords['CLAT'].grid
        started = time.monotonic()
        remap = build_remap(coords['CLAT'].values, coords['CLON'].values, grid)
        print(f'  Interpolation weights for {remap.sources} cells → {grid.width} × {grid.height} points: {time.monotonic() - started:.0f} s')

        land = None
        try:
            land_field = decoder(fetch(file_url('FR_LAND', run, 0)))
            if land_field.grid != source_grid:
                raise PipelineError('different grid')
            land = remap.apply(land_field.values)
        except Exception as err:
            print(f'  Land mask not available ({err}) – keeping all tiles.')

        def load(label: str, urls: dict[str, tuple[str, int]], expect_run: str, expect_grid: str) -> dict[str, Field]:
            """Download in parallel, then decode; key → (url, step); every file must hold `expect_run`, its step and
            the grid `expect_grid`."""
            with ThreadPoolExecutor(max_workers=workers) as pool:
                blobs = dict(zip(urls, pool.map(fetch, [u for u, _ in urls.values()])))
            stats.downloaded_files += len(blobs)
            stats.downloaded_bytes += sum(len(b) for b in blobs.values())
            fields = {}
            for key, blob in blobs.items():
                expect_step = urls[key][1]
                try:
                    f = decoder(blob)
                except Exception as err:
                    raise PipelineError(f'{label} {key} step {expect_step}: decoding failed: {err}') from err
                if f.run != expect_run or f.step != expect_step:
                    raise PipelineError(f'{label} {key} step {expect_step}: file contains run {f.run} step {f.step}')
                if f.grid != expect_grid:
                    raise PipelineError(f'{label} {key} step {expect_step}: grid differs from CLAT/CLON')
                fields[key] = f
            return fields

        comp: Composite | None = None
        gname, global_grid, offset = None, '', 0
        if global_run:
            grun, offset = global_run
            gname = run_name(grun)
            gc = {}
            for c in ('CLAT', 'CLON', 'FR_LAND'):
                try:
                    gc[c] = decoder(fetch(file_url(c, grun, 0, GLOBAL_BASE_URL)))
                except Exception as err:
                    raise PipelineError(f'ICON {c}: not available: {err}') from err
                if gc[c].run != gname:
                    raise PipelineError(f'ICON {c}: file contains run {gc[c].run}')
            global_grid = gc['CLAT'].grid
            if gc['CLON'].grid != global_grid or gc['FR_LAND'].grid != global_grid:
                raise PipelineError('ICON global CLAT, CLON and FR_LAND are on different grids')
            started = time.monotonic()
            comp = composite(area, grid, gc['CLAT'].values, gc['CLON'].values, blend)
            print(f'  ICON global {gname} (steps +{offset}) on {comp.targets.size} points around ICON-EU: {time.monotonic() - started:.0f} s')
            if land is not None:
                land = comp.compose(land, comp.interpolate(gc['FR_LAND'].values))
        out_grid = comp.area if comp else grid
        meta_tiles = tile_layout(out_grid, tile_size, land)
        prev_accum = prev_global_accum = None
        steps = []

        def load_step(step: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None]:
            urls = {key: (file_url(param, run, step), step) for param, key in VARIABLES.items()}
            eu = {key: remap.apply(f.values) for key, f in load('ICON-EU', urls, name, source_grid).items()}
            if comp is None:
                return eu, None
            urls = {}
            for param, key in VARIABLES.items():
                gs = global_step(param, offset + step)
                urls[key] = (file_url(param, global_run[0], gs, GLOBAL_BASE_URL), gs)
            ring = {key: comp.interpolate(f.values) for key, f in load('ICON', urls, gname, global_grid).items()}
            return eu, ring

        # Download the next step while the current one is encoded.
        with ThreadPoolExecutor(max_workers=1) as prefetch:
            pending = prefetch.submit(load_step, 0)
            for step in range(max_step + 1):
                fields, ring = pending.result()
                if step < max_step:
                    pending = prefetch.submit(load_step, step + 1)

                values = physical(fields, prev_accum)
                prev_accum = fields['tot_prec']
                if comp is not None:
                    ring_values = physical(ring, prev_global_accum)
                    prev_global_accum = ring['tot_prec']
                    values = {key: comp.compose(values[key], ring_values[key]) for key in values}

                wind = encode_channels(values, WIND_CHANNELS)
                weather = encode_channels(values, WEATHER_CHANNELS)
                images = {tmp / 'map' / f'step_{step:03d}.png': wind[::factor, ::factor]}
                for tid, t in meta_tiles.items():
                    sl = (slice(t['y0'], t['y0'] + t['height']), slice(t['x0'], t['x0'] + t['width']))
                    images[tmp / 'tiles' / tid / f'wind_{step:03d}.png'] = wind[sl]
                    images[tmp / 'tiles' / tid / f'weather_{step:03d}.png'] = weather[sl]
                # zlib releases the GIL: encode the PNGs of a step in parallel.
                with ThreadPoolExecutor(max_workers=os.cpu_count() or 2) as pool:
                    for path, data in zip(images, pool.map(png_bytes, images.values())):
                        stats.write(path, data)
                steps.append({'step': step, 'time': iso(run + timedelta(hours=step))})

        small = downsampled(out_grid, factor)
        meta = {
            'version': 1,
            'model': 'ICON-EU + ICON' if comp else 'ICON-EU',
            'source': 'Deutscher Wetterdienst (DWD), opendata.dwd.de',
            'license': 'CC BY 4.0',
            'attribution': ATTRIBUTION_GLOBAL if comp else ATTRIBUTION,
            'run': name,
            'runTime': iso(run),
            'generated': iso(datetime.now(timezone.utc)),
            'steps': steps,
            'grid': out_grid.as_json(),
            'map': {'factor': factor, 'path': 'map/step_{step}.png', **small.as_json()},
            'tiles': {
                'size': tile_size,
                'path': 'tiles/{id}/{kind}_{step}.png',
                'kinds': {'wind': list(WIND_CHANNELS), 'weather': list(WEATHER_CHANNELS)},
                'landOnly': land is not None,
                'index': meta_tiles,
            },
            'encoding': {
                'formula': 'value = min + byte / 255 * (max - min); row 0 = north; {step} = 3 digits (000)',
                'decode': 'weather PNGs carry pmsl in alpha: decode without premultiplied alpha (WebGL / createImageBitmap premultiplyAlpha: none)',
                'ranges': {k: {'min': lo, 'max': hi, 'unit': unit} for k, (lo, hi, unit) in ENCODING.items()},
                'map': list(WIND_CHANNELS),
            },
        }
        if comp:
            meta['sources'] = {
                'ICON-EU': {'run': name, **grid.bbox(0, 0, grid.width, grid.height)},
                'ICON': {'run': gname, 'stepOffset': offset, 'blend': blend, 'use': 'outside ICON-EU, faded into its edge over `blend` grid points'},
            }
        stats.write(tmp / 'meta.json', json.dumps(meta, separators=(',', ':')).encode())
        shutil.rmtree(final, ignore_errors=True)
        tmp.rename(final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise

    latest = {'run': name, 'runTime': iso(run), 'generated': meta['generated'], 'meta': f'{name}/meta.json', 'previous': previous}
    (out / 'latest.json').write_text(json.dumps(latest, indent=1) + '\n')
    return stats


def iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def published_runs(path: Path | None) -> tuple[str | None, str | None]:
    """(run, previous) from the currently published latest.json; missing or unreadable → None."""
    if not path or not path.is_file():
        return None, None
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None, None
    valid = lambda v: v if isinstance(v, str) and re.fullmatch(r'\d{10}', v) else None  # noqa: E731
    return (valid(data.get('run')), valid(data.get('previous'))) if isinstance(data, dict) else (None, None)


def check_published_age(published: str | None, now: datetime, max_age_h: float = MAX_PUBLISHED_AGE_H) -> None:
    """Fail when nothing newer can be published and the published data is too old (e.g. DWD changed its paths)."""
    if published is None:
        raise PipelineError('nothing published and no complete run at the DWD – check the source (BASE_URL)')
    age = (now - parse_run(published)).total_seconds() / 3600
    if age > max_age_h:
        raise PipelineError(
            f'published run {published} is {age:.0f} h old and the DWD has no newer complete run – check the source (BASE_URL)'
        )


def summary(lines: list[str]) -> None:
    text = '\n'.join(lines)
    print(text)
    path = os.environ.get('GITHUB_STEP_SUMMARY')
    if path:
        with open(path, 'a', encoding='utf-8') as fh:
            fh.write(text + '\n')


def set_output(key: str, value: str) -> None:
    path = os.environ.get('GITHUB_OUTPUT')
    if path:
        with open(path, 'a', encoding='utf-8') as fh:
            fh.write(f'{key}={value}\n')


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', type=Path, required=True, help='output folder (gets {run}/ and latest.json)')
    ap.add_argument('--published', type=Path, help='latest.json currently on the server (to skip runs already published)')
    ap.add_argument('--run', help='process this run (YYYYMMDDHH) instead of the newest complete one')
    ap.add_argument('--factor', type=int, default=DOWNSAMPLE, help='downsampling of the map texture')
    ap.add_argument('--steps', type=int, default=MAX_STEP, help='last forecast step (hours)')
    args = ap.parse_args(argv)

    started = time.monotonic()
    published, published_previous = published_runs(args.published)
    print(f'Published run: {published or "none"}')
    if args.run:
        run = parse_run(args.run)
        if not run_complete(run, dwd_listing, args.steps):
            raise PipelineError(f'run {args.run} is incomplete')
    else:
        run = select_run(candidate_runs(datetime.now(timezone.utc)), dwd_listing, published, args.steps)
    if run is None:
        summary(['### Wind data', f'Nothing to publish – the published run ({published or "none"}) stays.'])
        set_output('run', '')
        check_published_age(published, datetime.now(timezone.utc))
        return 0

    global_run = select_global(run, dwd_listing, args.steps)
    if global_run is None:
        print('::warning::No complete ICON global run – publishing the ICON-EU area only.')
    edge = f'ICON {run_name(global_run[0])}, steps +{global_run[1]}' if global_run else 'none – ICON-EU area only'
    print(f'Processing run {run_name(run)} (edge: {edge}) …')
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'latest.json').unlink(missing_ok=True)
    # Rebuilding the published run (manual --run) keeps its predecessor as "previous".
    previous = published_previous if published == run_name(run) else published
    stats = build_run(run, args.out, previous=previous, global_run=global_run, max_step=args.steps, factor=args.factor)
    duration = time.monotonic() - started
    summary([
        '### Wind data',
        f'- Run: **{run_name(run)}** (previous: {previous or "none"})',
        f'- Edge (ICON global): {edge}',
        f'- Downloaded: {stats.downloaded_files} files, {stats.downloaded_bytes / 1e6:.1f} MB',
        f'- Written: {stats.written_files} files, {stats.written_bytes / 1e6:.1f} MB',
        f'- Duration (build): {duration:.0f} s',
    ])
    set_output('run', run_name(run))
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except PipelineError as err:
        print(f'::error::Wind pipeline failed: {err}', file=sys.stderr)
        sys.exit(1)
