"""
Foehn per launch from MeteoSwiss ICON-CH1 (1 km), for ParaMeteo.

For every launch on either side of the Swiss main Alpine ridge, and every
hour of the latest ICON-CH1 run (33 h), this decides whether foehn blows
over the crests and how far down it reaches:

  valley  the foehn reaches the valley floor below the launch;
  aloft   it blows over the crests but stops above a colder layer, at `base`;
  none    no foehn flow over the crests.

How: the 700 hPa wind over the valley below the launch must cross the main
ridge toward it (from the south on the north side, from the north on the
south side) at 30 km/h or more. Then the column is walked down from 700 hPa,
model level by model level, while the air stays foehn air: still blowing
from the foehn side, at least 20 km/h (12 km/h in the lowest 300 m, where
the ground slows it) and well mixed, its potential temperature within 3 K
of the value at 700 hPa. The lowest level that passes is the foehn's base.
A cold pool under an inversion fails the temperature test; a calm valley
fails the wind test. Reaching the lowest model level (about 10 m above the
valley floor) means the foehn is in the valley.

Data: MeteoSwiss open data (opendatadocs.meteoswiss.ch), ICON-CH1-EPS
control run, GRIB2 on the native triangular grid. Every field is a fixed
16-bit message of 1.15 million cells, so instead of downloading 180 MB per
variable and hour, this reads only the bytes of the cells it needs with
HTTP range requests.

  python foehn/build.py --sites sites.json --out rows.json      # no upload
  APP_URL=... INTERNAL_CRON_SECRET=... python foehn/build.py --upload
"""

import argparse
import datetime as dt
import json
import math
import os
import re
import struct
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

STAC = 'https://data.geo.admin.ch/api/stac/v1'
MODELS = {'icon-ch1': 'ch.meteoschweiz.ogd-forecasting-icon-ch1'}
MULTI = ('U', 'V', 'T', 'P')
SINGLE = ('VMAX_10M',)
STEPS = 34                 # lead times 0..33 h
TOP_M = 5500               # model levels whose middle sits above this everywhere are not read
VALLEY_RADIUS_M = 4000     # the valley floor: the lowest cell this close to the launch
READ_COST_BYTES = 150_000  # one more range request costs about as long as this many bytes
WORKERS = 48

CREST_HPA = 700
CREST_MIN_KMH = 30.0       # same as foehnCrestWind in the app's config.ts
CREST_SECTOR = 45.0        # degrees either side of straight across the ridge
COLUMN_SECTOR = 90.0       # valleys channel the flow, so lower down it may turn more
COLUMN_MIN_KMH = 20.0
SURFACE_MIN_KMH = 12.0
SURFACE_LAYER_M = 300.0
THETA_SPREAD_K = 3.0


# ---------------------------------------------------------------- GRIB bytes

def _sm16(b):
    """GRIB's sign-and-magnitude 16-bit integer."""
    v = int.from_bytes(b, 'big')
    return -(v & 0x7FFF) if v & 0x8000 else v


def parse_header(buf):
    """Sections 0 to 6 of a GRIB2 message: its length, the simple-packing
    scale and where the packed values start. Raises if the message is not
    simple packing without a bitmap, which this reader cannot cut."""
    if buf[:4] != b'GRIB' or buf[7] != 2:
        raise ValueError('not a GRIB2 message')
    total = int.from_bytes(buf[8:16], 'big')
    pos = 16
    out = {'total': total}
    while pos + 5 <= len(buf):
        length = int.from_bytes(buf[pos:pos + 4], 'big')
        number = buf[pos + 4]
        if number == 5:
            if pos + 21 > len(buf):
                break
            out['count'] = int.from_bytes(buf[pos + 5:pos + 9], 'big')
            template = int.from_bytes(buf[pos + 9:pos + 11], 'big')
            if template != 0:
                raise ValueError(f'data representation template 5.{template}, expected simple packing 5.0')
            out['R'] = struct.unpack('>f', buf[pos + 11:pos + 15])[0]
            out['E'] = _sm16(buf[pos + 15:pos + 17])
            out['D'] = _sm16(buf[pos + 17:pos + 19])
            out['bits'] = buf[pos + 19]
            if out['bits'] % 8:
                raise ValueError(f"{out['bits']} bits per value, expected whole bytes")
        elif number == 6:
            if buf[pos + 5] != 255:
                raise ValueError('message has a bitmap')
        elif number == 7:
            out['data'] = pos + 5
            return out
        pos += length
    raise EOFError('header longer than the bytes read')


def decode(header, raw, index_from):
    """Values from packed bytes `raw` whose first value is cell `index_from`."""
    bits = header['bits']
    scale = 10.0 ** -header['D']
    if bits == 0:
        return lambda idx: np.full(len(idx), header['R'] * scale)
    width = bits // 8
    ints = np.frombuffer(raw, dtype=f'>u{width}' if width in (1, 2, 4) else None).astype(np.float64)
    values = (header['R'] + ints * 2.0 ** header['E']) * scale
    return lambda idx: values[np.asarray(idx) - index_from]


def clusters(cells, gap=None):
    """Sorted unique cell indices grouped into [first, last] runs. Without a
    gap, picks the one that costs least: fewer requests against fewer bytes."""
    if gap is None:
        options = [clusters(cells, g) for g in (1024, 4096, 16384, 65536, 262144, 2 ** 21)]
        return min(options, key=lambda runs: len(runs) * READ_COST_BYTES + 2 * sum(b - a + 1 for a, b in runs))
    out = []
    for c in cells:
        if out and c - out[-1][1] <= gap:
            out[-1][1] = c
        else:
            out.append([c, c])
    return out


_local = threading.local()


def http():
    if not hasattr(_local, 'session'):
        _local.session = requests.Session()
    return _local.session


def get_range(url, start, end):
    """Bytes start..end inclusive. Retries, because thousands of small reads meet a hiccup."""
    for attempt in range(4):
        try:
            r = http().get(url, headers={'Range': f'bytes={start}-{end}'}, timeout=60)
            if r.status_code == 206:
                return r.content, r.headers.get('Content-Range', '')
            if r.status_code == 200 and start == 0:
                return r.content[:end + 1], f'bytes 0-{end}/{len(r.content)}'
            raise IOError(f'HTTP {r.status_code}')
        except (IOError, requests.RequestException):
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))


class RemoteGrib:
    """One GRIB2 file on the open-data server, read message by message."""

    def __init__(self, url):
        self.url = url
        first, content_range = get_range(url, 0, 1023)
        self.size = int(content_range.rsplit('/', 1)[1])
        self.first = parse_header(first)
        self._offsets = None
        if self.size % self.first['total'] == 0:
            n = self.size // self.first['total']
            self._offsets = [i * self.first['total'] for i in range(n)]

    def offsets(self):
        """Message start offsets; walked one header at a time when lengths differ."""
        if self._offsets is None:
            out, pos = [], 0
            while pos < self.size:
                out.append(pos)
                head, _ = get_range(self.url, pos, pos + 15)
                pos += int.from_bytes(head[8:16], 'big')
            self._offsets = out
        return self._offsets

    def read(self, message, runs, cells):
        """Values of `cells` (sorted unique) in message number `message` (0-based)."""
        start = self.offsets()[message]
        head, _ = get_range(self.url, start, start + 1023)
        try:
            header = parse_header(head)
        except EOFError:
            head, _ = get_range(self.url, start, start + 8191)
            header = parse_header(head)
        if header['total'] != self.first['total'] and self._offsets is not None and len(set(np.diff(self._offsets))) == 1:
            raise ValueError('messages of different lengths in a file read as uniform')
        out = np.empty(len(cells))
        if header['bits'] == 0:
            out[:] = header['R'] * 10.0 ** -header['D']
            return out
        width = header['bits'] // 8
        pos = 0
        for first, last in runs:
            raw, _ = get_range(self.url, start + header['data'] + width * first, start + header['data'] + width * (last + 1) - 1)
            values = decode(header, raw, first)
            n = np.searchsorted(cells, last, side='right')
            out[pos:n] = values(cells[pos:n])
            pos = n
        return out


# ---------------------------------------------------------------- STAC

def stac_search(body):
    features = []
    url = STAC + '/search'
    while True:
        r = http().post(url, json=body, timeout=60)
        r.raise_for_status()
        page = r.json()
        features.extend(page.get('features', []))
        nxt = next((l for l in page.get('links', []) if l.get('rel') == 'next'), None)
        if not nxt:
            return features
        url = nxt['href']
        if nxt.get('method', 'GET').upper() == 'POST':
            body = nxt.get('body', body)
        else:
            r = http().get(url, timeout=60)
            r.raise_for_status()
            page = r.json()
            features.extend(page.get('features', []))
            if not any(l.get('rel') == 'next' for l in page.get('links', [])):
                return features
            body = None


def horizon_hours(text):
    m = re.fullmatch(r'P(\d+)DT(\d+)H(\d+)M(\d+)S', text)
    if not m:
        raise ValueError(f'odd horizon {text}')
    return int(m.group(1)) * 24 + int(m.group(2))


def asset_href(feature):
    return next(iter(feature['assets'].values()))['href']


def run_files(collection, var, ref):
    feats = stac_search({'collections': [collection], 'forecast:variable': var, 'forecast:perturbed': False,
                         'forecast:reference_datetime': ref, 'limit': 100})
    return {horizon_hours(f['properties']['forecast:horizon']): asset_href(f) for f in feats}


def latest_complete_run(collection, force=None):
    """The newest run with every lead time of every variable published. MeteoSwiss
    publishes lead times out of order, about two hours after the run starts."""
    if force:
        candidates = [force]
    else:
        feats = stac_search({'collections': [collection], 'forecast:variable': 'U_10M', 'forecast:perturbed': False,
                             'forecast:horizon': 'P0DT00H00M00S', 'limit': 20})
        candidates = sorted({f['properties']['forecast:reference_datetime'] for f in feats}, reverse=True)
    for ref in candidates:
        files = {var: run_files(collection, var, ref) for var in MULTI + SINGLE}
        missing = {var: STEPS - len(f) for var, f in files.items() if len(f) < STEPS}
        if not missing:
            return ref, files
        print(f'run {ref} incomplete: {missing}')
    raise RuntimeError('no complete ICON-CH1 run on the open-data server')


def static_files(collection):
    r = http().get(f'{STAC}/collections/{collection}/assets', timeout=60)
    r.raise_for_status()
    hrefs = {a['id']: a['href'] for a in r.json()['assets']}
    horizontal = next(h for k, h in hrefs.items() if k.startswith('horizontal_constants'))
    vertical = next(h for k, h in hrefs.items() if k.startswith('vertical_constants'))
    return horizontal, vertical


def read_horizontal(url):
    """Cell centres (degrees) and ground height (m) of the whole grid."""
    import eccodes
    data = http().get(url, timeout=300).content
    fields = {}
    pos = 0
    while pos < len(data):
        h = eccodes.codes_new_from_message(data[pos:])
        if h is None:
            break
        name = eccodes.codes_get(h, 'shortName')
        if name in ('tlat', 'tlon', 'h', 'clat', 'clon') and name not in fields:
            fields[name] = eccodes.codes_get_values(h)
        pos += eccodes.codes_get(h, 'totalLength')
        eccodes.codes_release(h)
    lat = fields.get('tlat', fields.get('clat'))
    lon = fields.get('tlon', fields.get('clon'))
    if lat is None or lon is None or 'h' not in fields:
        raise RuntimeError(f'horizontal constants without lat/lon/height: {sorted(fields)}')
    if np.nanmax(np.abs(lat)) < 2:   # radians
        lat, lon = np.degrees(lat), np.degrees(lon)
    return lat, lon, fields['h']


# ---------------------------------------------------------------- physics

def unit_vectors(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def valley_cells(sites, lat, lon, hsurf, radius_m=VALLEY_RADIUS_M):
    """For each launch, the lowest grid cell within `radius_m`: the valley floor below it."""
    from scipy.spatial import cKDTree
    tree = cKDTree(unit_vectors(lat, lon))
    points = unit_vectors(np.array([s['latitude'] for s in sites]), np.array([s['longitude'] for s in sites]))
    chord = 2 * math.sin(radius_m / 6371000.0 / 2)
    out = []
    for p in points:
        near = tree.query_ball_point(p, chord)
        if not near:
            near = [int(tree.query(p)[1])]
        out.append(int(min(near, key=lambda i: hsurf[i])))
    return out


def wind_from(u, v):
    return (270.0 - np.degrees(np.arctan2(v, u))) % 360.0


def angle_diff(a, b):
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def classify(z, u, v, t, p, side, floor):
    """One column, levels ordered from the ground up (z m, u v m/s, t K, p Pa).
    Returns the hour's foehn state, its base and the crest wind."""
    z, u, v, t, p = map(np.asarray, (z, u, v, t, p))
    theta = t * (100000.0 / p) ** 0.2857
    speed = np.hypot(u, v) * 3.6
    target = CREST_HPA * 100.0
    if p[-1] > target or p[0] < target:
        return None   # 700 hPa outside the column read
    i = int(np.argmax(p <= target))       # first level at or above 700 hPa
    w = (p[i - 1] - target) / (p[i - 1] - p[i]) if i > 0 else 0.0
    lerp = lambda a: a[i - 1] + w * (a[i] - a[i - 1]) if i > 0 else a[0]
    cu, cv = lerp(u), lerp(v)
    crest_speed = float(math.hypot(cu, cv) * 3.6)
    crest_deg = float(wind_from(cu, cv))
    crest_z = float(lerp(z))
    across = 180.0 if side == 'north' else 0.0
    out = {'crestSpeed': round(crest_speed), 'crestDeg': round(crest_deg) % 360, 'crestZ': round(crest_z)}
    if crest_speed < CREST_MIN_KMH or angle_diff(crest_deg, across) > CREST_SECTOR:
        return {**out, 'state': 'none', 'base': None}
    theta_crest = float(lerp(theta))
    base = crest_z
    reached = None
    for k in range(i - 1, -1, -1):
        low = z[k] - floor < SURFACE_LAYER_M
        ok = (theta[k] >= theta_crest - THETA_SPREAD_K
              and speed[k] >= (SURFACE_MIN_KMH if low else COLUMN_MIN_KMH)
              and angle_diff(float(wind_from(u[k], v[k])), across) <= COLUMN_SECTOR)
        if not ok:
            break
        base = float(z[k])
        reached = k
    if reached == 0:
        return {**out, 'state': 'valley', 'base': round(floor)}
    return {**out, 'state': 'aloft', 'base': round(base)}


# ---------------------------------------------------------------- the run

def build(sites, collection, force_run=None, log=lambda *a: print(*a, flush=True)):
    started = time.time()
    ref, files = latest_complete_run(collection, force_run)
    log(f'run {ref}')
    horizontal, vertical = static_files(collection)
    lat, lon, hsurf = read_horizontal(horizontal)
    log(f'grid {len(lat)} cells, lat {lat.min():.2f}..{lat.max():.2f}, lon {lon.min():.2f}..{lon.max():.2f}')

    valley = valley_cells(sites, lat, lon, hsurf)
    cells = np.array(sorted(set(valley)))
    runs = clusters(cells)
    col = {c: i for i, c in enumerate(cells)}
    log(f'{len(sites)} sites, {len(cells)} valley cells in {len(runs)} ranges, '
        f'{sum(b - a + 1 for a, b in runs) * 2 / 1e6:.2f} MB per field')

    hhl_file = RemoteGrib(vertical)
    n_half = len(hhl_file.offsets())
    with ThreadPoolExecutor(WORKERS) as pool:
        hhl = np.array(list(pool.map(lambda m: hhl_file.read(m, runs, cells), range(n_half))))   # (81, cells), top down
    full = 0.5 * (hhl[:-1] + hhl[1:])                                                            # (80, cells)
    levels = [k for k in range(full.shape[0]) if full[k].min() < TOP_M]
    log(f'{len(levels)} model levels below {TOP_M} m (of {full.shape[0]})')

    # Check once that message k is model level k+1 before trusting the order.
    check_order(files['U'][0], levels[0])

    # Every (lead time, variable, level) is a few small reads; one flat pool keeps them all in flight.
    with ThreadPoolExecutor(WORKERS) as pool:
        keys = [(step, var) for step in range(STEPS) for var in MULTI + SINGLE]
        gribs = dict(zip(keys, pool.map(lambda k: RemoteGrib(files[k[1]][k[0]]), keys)))
        log(f'{len(gribs)} files opened ({time.time() - started:.0f} s)')
        tasks = [(step, var, li) for step in range(STEPS) for var in MULTI for li in range(len(levels))]
        tasks += [(step, var, None) for step in range(STEPS) for var in SINGLE]
        values = pool.map(lambda t: gribs[t[0], t[1]].read(levels[t[2]] if t[2] is not None else 0, runs, cells), tasks)
        fields = {}
        for (step, var, li), v in zip(tasks, values):
            f = fields.setdefault(step, {})
            if li is None:
                f[var] = v
            else:
                f.setdefault(var, np.empty((len(levels), len(cells))))[li] = v
    log(f'{len(tasks)} fields read ({time.time() - started:.0f} s)')

    run_time = dt.datetime.fromisoformat(ref.replace('Z', '+00:00'))
    rows = []
    for step in range(STEPS):
        f = fields[step]
        valid = (run_time + dt.timedelta(hours=step)).strftime('%Y-%m-%dT%H:%M:%SZ')
        for s, cell in zip(sites, valley):
            j = col[cell]
            z = full[levels, j][::-1]
            res = classify(z, f['U'][::-1, j], f['V'][::-1, j], f['T'][::-1, j], f['P'][::-1, j], s['side'], float(hsurf[cell]))
            if res is None:
                continue
            rows.append({'siteSlug': s['slug'], 'validAt': valid, 'state': res['state'], 'base': res['base'],
                         'crestSpeed': res['crestSpeed'], 'crestDeg': res['crestDeg'],
                         'valleyGust': round(float(f['VMAX_10M'][j]) * 3.6), 'floor': round(float(hsurf[cell]))})
    return ref, rows


def check_order(url, level_index):
    import eccodes
    g = RemoteGrib(url)
    start = g.offsets()[level_index]
    data, _ = get_range(url, start, start + g.first['total'] - 1)
    h = eccodes.codes_new_from_message(data)
    level = eccodes.codes_get(h, 'level')
    eccodes.codes_release(h)
    if level != level_index + 1:
        raise RuntimeError(f'message {level_index} holds level {level}, expected {level_index + 1}')


def app_request(method, path, body=None):
    url = os.environ['APP_URL'].rstrip('/') + path
    headers = {'x-internal-cron-secret': os.environ['INTERNAL_CRON_SECRET']}
    for attempt in range(3):
        r = http().request(method, url, json=body, headers=headers, timeout=120)
        if r.status_code < 500:
            break
        time.sleep(5 * (attempt + 1))
    if r.status_code >= 300:
        raise RuntimeError(f'{method} {path}: HTTP {r.status_code} {r.text[:300]}')
    return r.json()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--model', default='icon-ch1', choices=sorted(MODELS))
    ap.add_argument('--sites', help='JSON file of sites instead of asking the app')
    ap.add_argument('--run', help='reference time, e.g. 2026-12-12T06:00:00Z (default: newest complete)')
    ap.add_argument('--out', help='also write the rows here')
    ap.add_argument('--upload', action='store_true', help='send the rows to the app')
    args = ap.parse_args(argv)

    if args.sites:
        with open(args.sites) as fh:
            sites = json.load(fh)
    else:
        sites = app_request('GET', '/api/internal/foehn')['sites']
    sites = [s for s in sites if s.get('side') in ('north', 'south')]
    if not sites:
        raise SystemExit('no Alpine sites to compute')

    ref, rows = build(sites, MODELS[args.model], args.run)
    counts = {k: sum(1 for r in rows if r['state'] == k) for k in ('valley', 'aloft', 'none')}
    print(f'{len(rows)} site-hours from {ref}: {counts}')
    if len(rows) < len(sites) * STEPS * 0.9:
        raise SystemExit(f'only {len(rows)} of {len(sites) * STEPS} site-hours computed')
    if args.out:
        with open(args.out, 'w') as fh:
            json.dump({'model': args.model, 'run': ref, 'rows': rows}, fh)
    if args.upload:
        saved = 0
        for i in range(0, len(rows), 1000):
            saved += app_request('POST', '/api/internal/foehn', {'model': args.model, 'run': ref, 'rows': rows[i:i + 1000]})['saved']
        print(f'uploaded {saved} rows')
    return 0


if __name__ == '__main__':
    sys.exit(main())
