#!/usr/bin/env python3
"""
Europe XC outlook from DWD ICON-EU open data.

Downloads a handful of ICON-EU fields for three hours of each of the next
five days, scores every land cell for cross-country potential, and writes
one small PNG per (day, hour) plus a manifest. The PNGs carry data, not
colours; the map decodes and paints them in the browser.

Each pixel is the mean of 2 x 2 model points (about 14 km), encoded as:
  R  XC score out of 40, times 3 (0..120), plus 128 where storms may build;
     255 means rain around that hour
  G  usable ceiling in metres above sea level / 50 (0..127, up to 6,350 m),
     plus 128 where that ceiling is a cumulus base rather than a blue top
  B  wind at 700 hPa (about 3,000 m): the high 4 bits give the direction it
     blows from in 16 sectors (0 = north, clockwise), the low 4 bits the
     speed in 4 km/h steps (15 = 60 km/h or more)
  A  255 over land, 0 over sea and outside the model

Beside them go hourly rain frames for the map's time rail, one grey PNG
per hour from 05 to 18 UTC (07 to 19 in Zurich, summer or winter) at the
model's full 0.0625 degree grid, one byte per point as the app's radar:
  0 outside the model, 1 dry, 2..255 = 0.1 x 2^((byte - 2) / 25) mm/h
over the hour up to the frame. After +78 h ICON-EU only writes every third
hour, so those frames hold the mean of the three hours up to them.

Usage:
  build.py --out DIR [--run YYYYMMDDHH] [--source URL_OR_DIR]

Without --run it takes the latest 00 or 12 UTC run. A 12 UTC run starts
at that day's 15 UTC frame.

The source defaults to https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p,
DWD's open data layout since December 2026: plain GRIB2, one folder per
variable, level, run and step, on the model's own triangular grid. Fields
are moved to the 0.0625 degree grid DWD published before (nearest model
cell), so the frames keep the size and bounds the app knows. A local
directory with the same layout works too (used by the tests), on either
grid.

Data: Deutscher Wetterdienst (DWD), ICON-EU, CC BY 4.0.
"""

import argparse
import datetime as dt
import io
import json
import os
import sys
import urllib.request

import numpy as np
import eccodes
from scipy.spatial import cKDTree
from PIL import Image

DWD_SOURCE = 'https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p'
DAYS = 5
# Frames in UTC: 11, 14 and 17 h in Swiss summer time, 10, 13 and 16 h in winter.
# ICON-EU writes every hour to +78 h and every third hour after, so these
# hours exist on all five days of the 00 and 12 UTC runs.
FRAME_HOURS_UTC = [9, 12, 15]
# Rain rate is the precipitation of the three hours up to the frame.
RAIN_HOURS = 3
# GRIB2 grid template of ICON's triangular grid, where DWD's files come since December 2026.
UNSTRUCTURED = 101
# The regular grid DWD published ICON-EU on before: 0.0625 degrees, 23.5 W to 62.5 E, 29.5 to 70.5 N.
REGULAR_NI, REGULAR_NJ = 1377, 657
REGULAR_WEST, REGULAR_NORTH, REGULAR_STEP = -23.5, 70.5, 0.0625
EARTH_RADIUS_KM = 6371.0
# ICON-EU cells are about 6.5 km apart: a point further than this from any cell is outside the model.
MAX_CELL_GAP_KM = 10.0
SINGLE = ['HTOP_DC', 'HBAS_CON', 'CAPE_ML', 'CLCT', 'TOT_PREC']
RAIN_MM_PER_H = 0.3
STORM_CAPE = 1200.0
DECIMATE = 2
# Rain for the rail: every hour it can show, 07-19 in Zurich in summer or winter.
RAIN_FRAME_HOURS_UTC = range(5, 19)
HOURLY_UNTIL_STEP = 78
LAST_STEP = 120
RAIN_FLOOR_MM_PER_H = 0.1
RAIN_STEPS_PER_DOUBLING = 25


# ---------------------------------------------------------------- scoring --

def score_cells(htop, hbas, cape, clct, rain_mm, wind_kmh, hsurf):
    """Score every cell for XC, out of 40. Arrays of equal shape; NaN = missing.

    Returns (score out of 40, usable ceiling in m ASL, rain flag, storm flag, cumulus flag).
    """
    has_base = np.isfinite(hbas) & (hbas > hsurf) & (hbas < htop)
    ceiling = np.where(has_base, hbas, htop)
    usable = np.clip(ceiling - hsurf, 0, None)
    # About 500 m of usable height is where local soaring starts, 2,000 m is a big XC day.
    lift = np.clip((usable - 500.0) / 1500.0, 0.0, 1.0)
    sun = 1.0 - 0.7 * np.clip((clct - 30.0) / 70.0, 0.0, 1.0)
    wind = np.where(wind_kmh <= 20.0, 1.0, np.clip(1.0 - (wind_kmh - 20.0) / 25.0 * 0.75, 0.15, 1.0))
    score = 40.0 * lift * sun * wind
    # Where storms may build, the day is at best Marginal (under 20), as on the site pages.
    storm = np.nan_to_num(cape) >= STORM_CAPE
    score = np.where(storm, np.minimum(score, 19.0), score)
    rain = rain_mm >= RAIN_MM_PER_H
    score = np.where(rain, 0.0, score)
    score = np.where(np.isfinite(score), score, 0.0)
    return score, np.where(np.isfinite(ceiling), ceiling, 0.0), rain, storm, has_base


def block_mean(values, weights):
    """Weighted mean of each DECIMATE x DECIMATE block. A last partial row or column is dropped."""
    d = DECIMATE
    h, w = values.shape[0] // d * d, values.shape[1] // d * d
    v = np.nan_to_num(values[:h, :w].astype(np.float64)).reshape(h // d, d, w // d, d)
    wt = weights[:h, :w].astype(np.float64).reshape(h // d, d, w // d, d)
    total = wt.sum(axis=(1, 3))
    return (v * wt).sum(axis=(1, 3)) / np.where(total > 0, total, 1.0)


def encode_frame(score40, ceiling, rain, storm, cumulus, u, v, land):
    """Pack one frame into RGBA bytes (north up). u and v in m/s."""
    # Thirds of a point keep the band edges smooth where the score changes slowly.
    r = np.where(rain, 255, np.round(np.clip(score40, 0, 40) * 3) + np.where(storm, 128, 0)).astype(np.uint8)
    g = (np.clip(np.round(ceiling / 50.0), 0, 127) + np.where(cumulus, 128, 0)).astype(np.uint8)
    u, v = np.nan_to_num(u), np.nan_to_num(v)
    speed = np.clip(np.round(np.hypot(u, v) * 3.6 / 4.0), 0, 15)
    blows_from = (np.degrees(np.arctan2(-u, -v)) + 360.0) % 360.0
    sector = np.round(blows_from / 22.5) % 16
    b = (sector * 16 + speed).astype(np.uint8)
    a = np.where(land, 255, 0).astype(np.uint8)
    return np.dstack([r, g, b, a])


def encode_rain(rate):
    """Rain rate in mm/h to bytes, as the app's radar frames: 0 outside the model, 1 dry, 2..255 wet."""
    out = np.ones(rate.shape, dtype=np.uint8)
    finite = np.isfinite(rate)
    wet = finite & (rate >= RAIN_FLOOR_MM_PER_H)
    steps = np.round(RAIN_STEPS_PER_DOUBLING * np.log2(np.where(wet, rate, RAIN_FLOOR_MM_PER_H) / RAIN_FLOOR_MM_PER_H))
    out[wet] = np.clip(2 + steps[wet], 2, 255).astype(np.uint8)
    out[~finite] = 0
    return out


# ------------------------------------------------------------------- GRIB --

class Grid:
    def __init__(self, ni, nj, lat_first, lat_last, lon_first, lon_last, j_positive):
        self.ni, self.nj = ni, nj
        self.lat_south, self.lat_north = min(lat_first, lat_last), max(lat_first, lat_last)
        self.lon_west, self.lon_east = lon_first, lon_last
        self.j_positive = j_positive

    def key(self):
        return (self.ni, self.nj, round(self.lat_south, 4), round(self.lon_west, 4))


def read_grib(data):
    """First message of a GRIB2 file as a north-up 2D array (NaN for missing) and its grid.

    On the model's triangular grid it returns the flat values and no grid."""
    gid = eccodes.codes_new_from_message(data)
    try:
        missing = eccodes.codes_get(gid, 'missingValue')
        # Points masked by the bitmap come back as missingValue.
        values = eccodes.codes_get_values(gid).astype(np.float64)
        values[values == missing] = np.nan
        if eccodes.codes_get(gid, 'gridDefinitionTemplateNumber') == UNSTRUCTURED:
            return values, None
        ni = eccodes.codes_get(gid, 'Ni')
        nj = eccodes.codes_get(gid, 'Nj')
        grid = Grid(
            ni, nj,
            eccodes.codes_get(gid, 'latitudeOfFirstGridPointInDegrees'),
            eccodes.codes_get(gid, 'latitudeOfLastGridPointInDegrees'),
            eccodes.codes_get(gid, 'longitudeOfFirstGridPointInDegrees'),
            eccodes.codes_get(gid, 'longitudeOfLastGridPointInDegrees'),
            eccodes.codes_get(gid, 'jScansPositively') == 1,
        )
    finally:
        eccodes.codes_release(gid)
    field = values.reshape(nj, ni)
    if grid.j_positive:
        field = field[::-1, :]
    if grid.lon_west > 180:
        grid.lon_west -= 360
    if grid.lon_east > 180:
        grid.lon_east -= 360
    return field, grid


def unit_vectors(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


class Regridder:
    """Nearest model cell for each point of the regular ICON-EU grid; NaN outside the model."""

    def __init__(self, clat, clon):
        lats = REGULAR_NORTH - REGULAR_STEP * np.arange(REGULAR_NJ)
        lons = REGULAR_WEST + REGULAR_STEP * np.arange(REGULAR_NI)
        lon2, lat2 = np.meshgrid(lons, lats)
        cells = np.isfinite(clat) & np.isfinite(clon)
        numbers = np.flatnonzero(cells)
        tree = cKDTree(unit_vectors(clat[cells], clon[cells]))
        distance, nearest = tree.query(unit_vectors(lat2.ravel(), lon2.ravel()))
        shape = (REGULAR_NJ, REGULAR_NI)
        self.index = numbers[nearest].reshape(shape)
        self.outside = (distance * EARTH_RADIUS_KM > MAX_CELL_GAP_KM).reshape(shape)
        self.grid = Grid(
            REGULAR_NI, REGULAR_NJ,
            REGULAR_NORTH, REGULAR_NORTH - REGULAR_STEP * (REGULAR_NJ - 1),
            REGULAR_WEST, REGULAR_WEST + REGULAR_STEP * (REGULAR_NI - 1),
            False,
        )

    def apply(self, values):
        field = values[self.index]
        field[self.outside] = np.nan
        return field


class Source:
    def __init__(self, base, run):
        self.base = base.rstrip('/')
        self.run = run
        # Run folders are named by the run's start, e.g. 2026-12-11T00:00.
        self.run_dir = f'{run[0:4]}-{run[4:6]}-{run[6:8]}T{run[8:10]}:00'
        # Total precipitation by step: one frame's total is the next frame's start.
        self._rain = {}
        self._regridder = None

    def _get(self, rel):
        if self.base.startswith('http'):
            url = f'{self.base}/{rel}'
            with urllib.request.urlopen(url, timeout=120) as response:
                return response.read()
        with open(os.path.join(self.base, rel), 'rb') as handle:
            return handle.read()

    def single(self, var, step):
        if var != 'TOT_PREC':
            return self._single(var, step)
        if step not in self._rain:
            self._rain[step] = self._single(var, step)
        return self._rain[step]

    def _read(self, rel):
        field, grid = read_grib(self._get(rel))
        if grid is not None:
            return field, grid
        if self._regridder is None:
            clat, _ = read_grib(self._get(f'CLAT/r/{self.run_dir}/s/PT000H00M.grib2'))
            clon, _ = read_grib(self._get(f'CLON/r/{self.run_dir}/s/PT000H00M.grib2'))
            self._regridder = Regridder(clat, clon)
        return self._regridder.apply(field), self._regridder.grid

    def _single(self, var, step):
        return self._read(f'{var}/r/{self.run_dir}/s/PT{step:03d}H00M.grib2')

    def pressure(self, var, level, step):
        # Levels are in pascals: 700 hPa is 70000.
        return self._read(f'{var}/lvt1/100/lv1/{level * 100}/r/{self.run_dir}/s/PT{step:03d}H00M.grib2')

    def invariant(self, var):
        return self._read(f'{var}/r/{self.run_dir}/s/PT000H00M.grib2')


# ------------------------------------------------------------------- main --

def latest_run(now):
    """The most recent 00 or 12 UTC run old enough to be complete on the server (about 3.5 h)."""
    ready = now - dt.timedelta(hours=4)
    return ready.strftime('%Y%m%d') + ('12' if ready.hour >= 12 else '00')


def build_rain(source, out_dir, run_time, grid):
    """Hourly rain frames for the rail. Returns their manifest entries."""
    frames = []
    totals = {}

    def total(step):
        # Totals only, not source.single's cache: this reads about 80 steps of the full grid.
        if step not in totals:
            if step == 0:
                field, g = source._single('TOT_PREC', 1)
                totals[0] = np.zeros_like(field)
            else:
                field, g = source._single('TOT_PREC', step)
                if g.key() != grid.key():
                    raise SystemExit(f'TOT_PREC at +{step} h is on another grid')
                totals[step] = field
        return totals[step]

    for day in range(DAYS + 1):
        for hour in RAIN_FRAME_HOURS_UTC:
            valid = run_time.replace(hour=0) + dt.timedelta(days=day, hours=hour)
            step = int((valid - run_time).total_seconds() // 3600)
            if step < 1 or step > LAST_STEP:
                continue
            span = 1 if step <= HOURLY_UNTIL_STEP else 3
            if step % span:
                continue
            rate = np.clip(total(step) - total(step - span), 0, None) / span
            for old in [k for k in totals if k < step - 3]:
                del totals[old]
            name = f'{source.run}/{valid.strftime("%Y%m%dT%H")}-rain.png'
            Image.fromarray(encode_rain(rate), 'L').save(os.path.join(out_dir, name), optimize=True)
            frames.append({'time': valid.strftime('%Y-%m-%dT%H:00:00Z'), 'file': name, 'hours': span})
            print(f'{name}: wettest {round(float(np.nanmax(rate)), 1)} mm/h', flush=True)
    return frames


def build(source, out_dir, now):
    run_time = dt.datetime.strptime(source.run, '%Y%m%d%H').replace(tzinfo=dt.timezone.utc)
    hsurf, grid = source.invariant('HSURF')
    fr_land, _ = source.invariant('FR_LAND')
    land = (np.nan_to_num(fr_land) >= 0.5).astype(np.float64)
    everywhere = np.ones_like(land)
    os.makedirs(os.path.join(out_dir, source.run), exist_ok=True)

    frames = []
    # A 12 UTC run ends at midday of a sixth calendar day.
    for day in range(DAYS + 1):
        for hour in FRAME_HOURS_UTC:
            valid = run_time.replace(hour=0) + dt.timedelta(days=day, hours=hour)
            step = int((valid - run_time).total_seconds() // 3600)
            if step < RAIN_HOURS or step > 120:
                continue
            fields = {}
            for var in SINGLE:
                field, g = source.single(var, step)
                if g.key() != grid.key():
                    raise SystemExit(f'{var} at +{step} h is on another grid')
                fields[var] = field
            previous, _ = source.single('TOT_PREC', step - RAIN_HOURS)
            rain_mm = np.clip(fields['TOT_PREC'] - previous, 0, None) / RAIN_HOURS
            u, _ = source.pressure('U', 700, step)
            v, _ = source.pressure('V', 700, step)
            wind_kmh = np.hypot(u, v) * 3.6
            score40, ceiling, rain, storm, cumulus = score_cells(
                fields['HTOP_DC'], fields['HBAS_CON'], fields['CAPE_ML'], fields['CLCT'], rain_mm, wind_kmh, hsurf,
            )
            storm = block_mean(storm, land) >= 0.5
            # A block that counts as stormy keeps the Marginal cap after averaging.
            score40 = np.where(storm, np.minimum(block_mean(score40, land), 19.0), block_mean(score40, land))
            rain = block_mean(rain, land) >= 0.5
            rgba = encode_frame(
                score40,
                block_mean(ceiling, land),
                rain,
                storm & ~rain,
                block_mean(cumulus, land) >= 0.5,
                block_mean(u, everywhere),
                block_mean(v, everywhere),
                block_mean(land, everywhere) >= 0.5,
            )
            name = f'{source.run}/{valid.strftime("%Y%m%dT%H")}.png'
            Image.fromarray(rgba, 'RGBA').save(os.path.join(out_dir, name), optimize=True)
            frames.append({'time': valid.strftime('%Y-%m-%dT%H:00:00Z'), 'file': name})
            print(f'{name}: best score {round(float(score40.max()))} of 40', flush=True)

    if not frames:
        raise SystemExit(f'run {source.run} has no frames')
    rain_frames = build_rain(source, out_dir, run_time, grid)
    height, width = rgba.shape[:2]
    lat_step = (grid.lat_north - grid.lat_south) / (grid.nj - 1)
    lon_step = (grid.lon_east - grid.lon_west) / (grid.ni - 1)
    west = grid.lon_west - lon_step / 2
    north = grid.lat_north + lat_step / 2
    manifest = {
        'model': 'ICON-EU',
        'run': source.run,
        'generatedAt': now.strftime('%Y-%m-%dT%H:%M:%SZ'),
        # Outer edges of the pixels: west, south, east, north.
        'bounds': [
            round(west, 5),
            round(north - lat_step * DECIMATE * height, 5),
            round(west + lon_step * DECIMATE * width, 5),
            round(north, 5),
        ],
        'width': width,
        'height': height,
        'encoding': {
            'score': '(R & 127) / 3, R & 128 storms, 255 rain',
            'ceiling': '(G & 127) * 50 m, G & 128 cumulus base',
            'wind700': '(B >> 4) * 22.5 deg from, (B & 15) * 4 km/h',
            'land': 'A = 255',
        },
        'frames': frames,
        # Rain for the rail, on the model's own grid.
        'rain': {
            'bounds': [
                round(west, 5),
                round(north - lat_step * grid.nj, 5),
                round(west + lon_step * grid.ni, 5),
                round(north, 5),
            ],
            'width': grid.ni,
            'height': grid.nj,
            'encoding': '0 outside the model, 1 dry, else 0.1 * 2^((byte - 2) / 25) mm/h over the hours up to the frame',
            'frames': rain_frames,
        },
        'attribution': 'Deutscher Wetterdienst (DWD), ICON-EU, CC BY 4.0',
    }
    with open(os.path.join(out_dir, 'latest.json'), 'w') as handle:
        json.dump(manifest, handle, indent=1)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--out', required=True)
    parser.add_argument('--run')
    parser.add_argument('--source', default=DWD_SOURCE)
    args = parser.parse_args(argv)
    now = dt.datetime.now(dt.timezone.utc)
    run = args.run or latest_run(now)
    manifest = build(Source(args.source, run), args.out, now)
    print(f'{len(manifest["frames"])} frames for run {run}')


if __name__ == '__main__':
    sys.exit(main())
