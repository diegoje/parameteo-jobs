"""Throwaway probe: what do MeteoSwiss ICON-CH1 GRIB files look like?"""
import json, sys, time, urllib.request
import eccodes

STAC = 'https://data.geo.admin.ch/api/stac/v1'
COLL = 'ch.meteoschweiz.ogd-forecasting-icon-ch1'

def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={'content-type': 'application/json'})
    return json.load(urllib.request.urlopen(req, timeout=60))

def search(var, horizon, ref=None):
    body = {'collections': [COLL], 'forecast:variable': var, 'forecast:perturbed': False, 'forecast:horizon': horizon, 'limit': 20}
    if ref: body['forecast:reference_datetime'] = ref
    feats = post(STAC + '/search', body)['features']
    feats.sort(key=lambda f: f['properties']['forecast:reference_datetime'])
    return feats

def href(f):
    return next(iter(f['assets'].values()))['href']

def describe(data, label, maxmsg=200):
    print('==', label, len(data), 'bytes')
    off = 0; i = 0
    while off < len(data) and i < maxmsg:
        h = eccodes.codes_new_from_message(data[off:])
        if h is None: break
        def g(k):
            try: return eccodes.codes_get(h, k)
            except Exception: return None
        tl = g('totalLength')
        print(i, 'off', off, 'len', tl, g('shortName'), g('typeOfLevel'), g('level'), g('topLevel'), g('bottomLevel'), g('packingType'), g('bitsPerValue'), g('numberOfValues'), g('gridType'), g('uuidOfHGrid') if i == 0 else '')
        eccodes.codes_release(h)
        off += tl; i += 1

feats = search('U', 'P0DT06H00M00S')
for f in feats: print(f['id'], f['properties']['forecast:reference_datetime'])
latest = feats[-1]
u = href(latest)
req = urllib.request.Request(u, method='HEAD'); r = urllib.request.urlopen(req, timeout=60); print('HEAD', dict(r.headers))
req = urllib.request.Request(u, headers={'Range': 'bytes=0-99'}); r = urllib.request.urlopen(req, timeout=60); print('RANGE', r.status, r.headers.get('Content-Range'), len(r.read()))
t = time.time(); data = urllib.request.urlopen(u, timeout=300).read(); print('download s', time.time() - t)
describe(data, 'U +6h')
ref = latest['properties']['forecast:reference_datetime']
for var in ['U_10M', 'T_2M', 'VMAX_10M', 'PMSL', 'T', 'P']:
    fs = search(var, 'P0DT06H00M00S', ref)
    if fs:
        d = urllib.request.urlopen(href(fs[-1]), timeout=300).read(); describe(d, var, maxmsg=3 if var in ('T','P') else 5)
# horizons available for this run
body = {'collections': [COLL], 'forecast:variable': 'U_10M', 'forecast:perturbed': False, 'forecast:reference_datetime': ref, 'limit': 100}
print('horizons', sorted(f['properties']['forecast:horizon'] for f in post(STAC + '/search', body)['features']))
assets = json.load(urllib.request.urlopen(STAC + '/collections/' + COLL + '/assets', timeout=60))['assets']
for a in assets:
    d = urllib.request.urlopen(a['href'], timeout=300).read()
    if a['id'].endswith('.csv'):
        print(d.decode()[:200])
        for line in d.decode().splitlines():
            if line.split(';')[0].strip('"') in ('U','V','T','P','HHL','HSURF','CLAT','CLON','U_10M','T_2M','TD_2M','VMAX_10M','PS','PMSL'): print(line)
    else:
        describe(d, a['id'], maxmsg=100)
