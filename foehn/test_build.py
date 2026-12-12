"""Tests for the foehn builder: the GRIB range decoder and the column rules.

  python foehn/test_build.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build  # noqa: E402


def grib_message(values, bits=16):
    """A real GRIB2 message with simple packing, written by eccodes."""
    import eccodes
    h = eccodes.codes_grib_new_from_samples('GRIB2')
    eccodes.codes_set(h, 'Ni', len(values))
    eccodes.codes_set(h, 'Nj', 1)
    eccodes.codes_set(h, 'packingType', 'grid_simple')
    eccodes.codes_set(h, 'bitsPerValue', bits)
    eccodes.codes_set_values(h, values)
    msg = eccodes.codes_get_message(h)
    decoded = eccodes.codes_get_values(h)
    eccodes.codes_release(h)
    return msg, decoded


def test_decoder_matches_eccodes():
    rng = np.random.default_rng(1)
    values = 250 + 40 * rng.random(5000)
    msg, expected = grib_message(values)
    header = build.parse_header(msg)
    assert header['total'] == len(msg)
    assert header['count'] == 5000 and header['bits'] == 16
    cells = np.array([0, 3, 17, 2000, 2001, 4999])
    runs = build.clusters(cells, gap=100)
    assert runs == [[0, 17], [2000, 2001], [4999, 4999]]
    got = np.empty(len(cells))
    pos = 0
    for first, last in runs:
        raw = msg[header['data'] + 2 * first:header['data'] + 2 * (last + 1)]
        n = np.searchsorted(cells, last, side='right')
        got[pos:n] = build.decode(header, raw, first)(cells[pos:n])
        pos = n
    assert np.allclose(got, expected[cells], atol=1e-6), (got, expected[cells])


def test_clusters_trade_requests_for_bytes():
    near = np.array([10, 20, 30])
    assert build.clusters(near) == [[10, 30]]
    far = np.array([10, 900_000])           # 1.8 MB apart: two reads beat one
    assert build.clusters(far) == [[10, 10], [900_000, 900_000]]


def test_negative_scale_factors():
    values = np.linspace(-0.004, 0.009, 300)    # small numbers force a negative binary scale
    msg, expected = grib_message(values)
    header = build.parse_header(msg)
    assert header['E'] < 0
    cells = np.arange(300)
    raw = msg[header['data']:header['data'] + 600]
    assert np.allclose(build.decode(header, raw, 0)(cells), expected, atol=1e-9)


def test_rejects_other_packing():
    msg, _ = grib_message(np.arange(10.0), bits=12)
    try:
        build.parse_header(msg)
    except ValueError:
        return
    raise AssertionError('12-bit packing should be refused')


def column(winds, thetas, floor=500.0, top=5000.0, n=40):
    """A column from the ground up: wind (km/h, from-degrees) and potential temperature by height."""
    z = np.linspace(floor + 10, top, n)
    p = 101325 * (1 - 2.25577e-5 * z) ** 5.25588
    speed = np.interp(z, *zip(*winds[0]))
    deg = winds[1]
    theta = np.interp(z, *zip(*thetas))
    t = theta / (100000.0 / p) ** 0.2857
    u = -speed / 3.6 * np.sin(np.radians(deg))
    v = -speed / 3.6 * np.cos(np.radians(deg))
    return z, u, v, t, p


def test_foehn_in_the_valley():
    # South wind 60 km/h aloft, 30 near the ground, well mixed down to the floor.
    z, u, v, t, p = column(([(500, 30), (3000, 60), (5000, 70)], 180), [(500, 299), (5000, 300)])
    r = build.classify(z, u, v, t, p, 'north', 500.0)
    assert r['state'] == 'valley' and r['base'] == 500, r
    assert 55 <= r['crestSpeed'] <= 65 and abs(r['crestDeg'] - 180) <= 1


def test_foehn_above_a_cold_pool():
    # Same flow aloft, but the lowest 900 m are 8 K colder and calm: it stays above.
    z, u, v, t, p = column(([(500, 5), (1300, 5), (1500, 40), (3000, 60), (5000, 70)], 180),
                           [(500, 290), (1300, 292), (1450, 299.5), (5000, 300)])
    r = build.classify(z, u, v, t, p, 'north', 500.0)
    assert r['state'] == 'aloft', r
    assert 1300 <= r['base'] <= 1600, r


def test_no_foehn_from_the_wrong_side():
    # North wind over a north-side launch is not foehn there.
    z, u, v, t, p = column(([(500, 30), (5000, 70)], 0), [(500, 299), (5000, 300)])
    assert build.classify(z, u, v, t, p, 'north', 500.0)['state'] == 'none'
    # ...but it is on the south side.
    assert build.classify(z, u, v, t, p, 'south', 500.0)['state'] == 'valley'


def test_weak_crest_wind_is_not_foehn():
    z, u, v, t, p = column(([(500, 10), (5000, 25)], 180), [(500, 299), (5000, 300)])
    assert build.classify(z, u, v, t, p, 'north', 500.0)['state'] == 'none'


def test_calm_valley_floor_stops_short():
    # Mixed air, but the lowest 300 m are calm: the foehn stops just above the floor.
    z, u, v, t, p = column(([(500, 4), (800, 4), (900, 35), (5000, 70)], 190), [(500, 299), (5000, 300)])
    r = build.classify(z, u, v, t, p, 'north', 500.0)
    assert r['state'] == 'aloft' and 800 <= r['base'] <= 1000, r


def test_horizon_and_wind_from():
    assert build.horizon_hours('P1DT09H00M00S') == 33
    assert build.horizon_hours('P0DT00H00M00S') == 0
    assert round(float(build.wind_from(0.0, 10.0))) == 180      # blowing north = from the south
    assert round(float(build.wind_from(-10.0, 0.0))) == 90       # blowing west = from the east


def test_valley_cell_is_lowest_nearby():
    lat = np.array([46.0, 46.01, 46.02, 46.2])
    lon = np.array([8.0, 8.0, 8.0, 8.0])
    hs = np.array([1500.0, 600.0, 900.0, 200.0])
    sites = [{'latitude': 46.0, 'longitude': 8.0}]
    assert build.valley_cells(sites, lat, lon, hs) == [1]    # the 200 m cell is 22 km away


if __name__ == '__main__':
    tests = [(name, fn) for name, fn in globals().items() if name.startswith('test_')]
    for name, fn in tests:
        fn()
        print('ok', name)
    print(f'{len(tests)} tests passed')
