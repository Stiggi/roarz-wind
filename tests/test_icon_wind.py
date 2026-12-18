"""Unit tests for pipeline/icon_wind.py (no network, no ecCodes; SciPy for the interpolation). Run: python -m unittest discover -s tests -p 'test_*.py'"""

import io
import json
import re
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'pipeline'))
import icon_wind as iw  # noqa: E402

RUN = datetime(2026, 10, 12, 0, tzinfo=timezone.utc)
NAME = '2026101200'


def png_roundtrip(pixels: np.ndarray) -> np.ndarray:
    """Encode to PNG and read back unchanged (no premultiplied alpha), as the browser must."""
    return np.asarray(Image.open(io.BytesIO(iw.png_bytes(pixels))))


class Encoding(unittest.TestCase):
    LIMITS = {'u': 0.3, 'v': 0.3, 'gust': 0.3, 't2m': 0.5, 'precip': 0.1, 'clct': 0.5, 'pmsl': 0.5}

    def test_png_roundtrip_all_variables(self):
        rng = np.random.default_rng(1)
        fields = {k: rng.uniform(lo, hi, (37, 53)) for k, (lo, hi, _) in iw.ENCODING.items()}
        for names in (iw.WIND_CHANNELS, iw.WEATHER_CHANNELS):
            back = png_roundtrip(iw.encode_channels(fields, names))
            self.assertEqual(back.shape, (37, 53, len(names)))
            for i, name in enumerate(names):
                lo, hi, _ = iw.ENCODING[name]
                err = np.abs(iw.decode(back[..., i], lo, hi) - fields[name]).max()
                self.assertLess(err, self.LIMITS[name], name)

    def test_alpha_channel_survives_even_when_transparent(self):
        # pmsl at the bottom of its range gives alpha 0 – the other channels must not be lost.
        fields = {'t2m': np.full((2, 2), 20.0), 'precip': np.full((2, 2), 3.0), 'clct': np.full((2, 2), 50.0), 'pmsl': np.full((2, 2), 940.0)}
        back = png_roundtrip(iw.encode_channels(fields, iw.WEATHER_CHANNELS))
        self.assertEqual(back[0, 0, 3], 0)
        self.assertAlmostEqual(iw.decode(back[0, 0, 0], -40, 45), 20.0, delta=0.5)
        self.assertAlmostEqual(iw.decode(back[0, 0, 1], 0, 20), 3.0, delta=0.1)

    def test_values_outside_the_range_are_clipped(self):
        self.assertEqual(list(iw.encode(np.array([-99.0, 0.0, 99.0]), -30, 30)), [0, 128, 255])
        self.assertEqual(iw.encode(np.array([45.0]), 0, 40)[0], 255)


class Precipitation(unittest.TestCase):
    def test_deaccumulation(self):
        accum = [np.array([0.0, 0.0]), np.array([1.2, 0.0]), np.array([1.2, 0.5]), np.array([3.0, 0.5]), np.array([2.99, 0.6])]
        prev, out = None, []
        for a in accum:
            out.append(iw.deaccumulate(a, prev))
            prev = a
        np.testing.assert_allclose(out, [[0, 0], [1.2, 0], [0, 0.5], [1.8, 0], [0, 0.1]], atol=1e-9)
        self.assertTrue(all((o >= 0).all() for o in out), 'never negative (packing noise)')

    def test_first_step_is_zero(self):
        np.testing.assert_array_equal(iw.deaccumulate(np.array([0.3, 2.0]), None), [0, 0])


# ---------------------------------------------------------------------------------------------- fakes


URL_RE = re.compile(r'/p/(\w+)/r/(\d{4})-(\d\d)-(\d\d)T(\d\d)%3A00/s/(?:PT(\d{3})H00M\.grib2)?$')


def parse_url(url: str) -> tuple[str, str, int | None]:
    """(parameter, run YYYYMMDDHH, step or None for a folder) of a DWD URL."""
    m = URL_RE.search(url)
    if not m:
        raise AssertionError(f'unexpected url {url}')
    return m[1], ''.join(m.group(2, 3, 4, 5)), None if m[6] is None else int(m[6])


def listing_for(runs: dict[datetime, int], missing: set[tuple[str, int]] = frozenset()):
    """Fake DWD listing: each run has steps 0..max_step for all variables, minus (var, step) in `missing`."""

    def listing(url: str) -> set[str]:
        param, name, _ = parse_url(url)
        last = {iw.run_name(r): s for r, s in runs.items()}.get(name)
        if last is None:
            return set()
        if param in ('CLAT', 'CLON', 'FR_LAND'):
            return {iw.CONSTANT_FILE}
        return {iw.FILE_TEMPLATE.format(step=s) for s in range(last + 1) if (param, s) not in missing}

    return listing


GRID = iw.Grid(west=0.0, north=60.0, dlon=0.05, dlat=0.05, width=300, height=200)  # tiles 3 × 2 at size 128
LAT, LON = (a.ravel() for a in iw.grid_points(GRID))  # fake ICON cells: the target points themselves (exact)


def fake_fetch(url: str) -> bytes:
    param, name, step = parse_url(url)
    return json.dumps({'run': name, 'step': step, 'var': param}).encode()


def fake_decoder(fail: tuple[str, int] | None = None, wrong_step: tuple[str, int] | None = None, other_grid: str | None = None):
    """Fields with known values: u = 3, v = −4, gust = 7, t = 15 °C, precipitation 0.5 mm per hour, …"""

    def decode(blob: bytes) -> iw.Field:
        d = json.loads(blob)
        var, step = d['var'], d['step']
        grid = 'other' if var == other_grid else 'icon-eu'
        if var in ('CLAT', 'CLON'):
            return iw.Field(LAT if var == 'CLAT' else LON, grid, d['run'], 0)
        if var == 'FR_LAND':
            land = np.zeros((GRID.height, GRID.width))
            land[150:, 0:100] = 1  # land only in the lower-left tile 1_0 …
            land[10, 200] = 0.2  # … and one island point in tile 0_1
            return iw.Field(land.ravel(), grid, d['run'], 0)
        if fail == (var, step):
            raise RuntimeError('ECCODES ERROR: corrupt message')
        values = {
            'U_10M': 3.0,
            'V_10M': -4.0,
            'VMAX_10M': 7.0,
            'T_2M': 288.15,
            'TOT_PREC': 0.5 * step,
            'CLCT': 40.0,
            'PMSL': 101300.0,
        }[var]
        reported = step + 1 if wrong_step == (var, step) else step
        return iw.Field(np.full(LAT.size, values), grid, d['run'], reported)

    return decode


# ---------------------------------------------------------------------------------------------- publishing


class RunSelection(unittest.TestCase):
    NOW = datetime(2026, 10, 12, 7, 40, tzinfo=timezone.utc)

    def test_candidates_are_the_last_runs_newest_first(self):
        runs = iw.candidate_runs(self.NOW, 3)
        self.assertEqual([iw.run_name(r) for r in runs], ['2026101206', '2026101203', '2026101200'])

    def test_partial_newest_run_is_skipped(self):
        r06, r03 = iw.candidate_runs(self.NOW, 2)
        partial, full = listing_for({r06: 48}, missing={('VMAX_10M', 48)}), listing_for({r03: 48})
        listing = lambda url: partial(url) | full(url)  # noqa: E731
        self.assertFalse(iw.run_complete(r06, listing))
        self.assertEqual(iw.select_run([r06, r03], listing, None), r03)

    def test_run_without_grid_coordinates_is_skipped(self):
        r06, r03 = iw.candidate_runs(self.NOW, 2)
        full = listing_for({r06: 48, r03: 48})
        listing = lambda url: set() if '/CLON/' in url and '06%3A00' in url else full(url)  # noqa: E731
        self.assertEqual(iw.select_run([r06, r03], listing, None), r03)

    def test_urls(self):
        self.assertEqual(
            iw.file_url('U_10M', datetime(2026, 12, 18, 15, tzinfo=timezone.utc), 7),
            'https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p/U_10M/r/2026-12-18T15%3A00/s/PT007H00M.grib2',
        )

    def test_run_with_too_few_steps_is_skipped(self):
        r06, r03 = iw.candidate_runs(self.NOW, 2)
        self.assertEqual(iw.select_run([r06, r03], listing_for({r06: 30, r03: 51}), None), r03)

    def test_nothing_complete_publishes_nothing(self):
        r06, r03 = iw.candidate_runs(self.NOW, 2)
        self.assertIsNone(iw.select_run([r06, r03], listing_for({r06: 47, r03: 20}), None))

    def test_already_published_run_is_not_rebuilt(self):
        r06, r03 = iw.candidate_runs(self.NOW, 2)
        listing = listing_for({r06: 40, r03: 48})
        self.assertIsNone(iw.select_run([r06, r03], listing, '2026101203'))
        self.assertEqual(iw.select_run([r06, r03], listing, '2026101200'), r03)

    def test_published_runs_reads_latest_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'latest.json'
            self.assertEqual(iw.published_runs(p), (None, None))
            p.write_text('{"run": "2026101203", "previous": "2026101200"}')
            self.assertEqual(iw.published_runs(p), ('2026101203', '2026101200'))
            p.write_text('{"run": "../../etc"}')
            self.assertEqual(iw.published_runs(p), (None, None))
            p.write_text('not json')
            self.assertEqual(iw.published_runs(p), (None, None))

    def test_outdated_published_run_fails(self):
        iw.check_published_age('2026101200', self.NOW)  # 7.7 h: normal
        with self.assertRaisesRegex(iw.PipelineError, '14 h old'):
            iw.check_published_age('2026101118', self.NOW)  # 13.7 h
        with self.assertRaisesRegex(iw.PipelineError, 'nothing published'):
            iw.check_published_age(None, self.NOW)


class Remap(unittest.TestCase):
    def test_linear_fields_are_reproduced_from_scattered_points(self):
        rng = np.random.default_rng(3)
        grid = iw.Grid(west=5.0, north=55.0, dlon=0.1, dlat=0.1, width=40, height=30)
        lat = np.concatenate([rng.uniform(51.5, 55.5, 3000), [51.5, 51.5, 55.5, 55.5]])
        lon = np.concatenate([rng.uniform(4.5, 9.5, 3000), [4.5, 9.5, 4.5, 9.5]])
        remap = iw.build_remap(lat, lon, grid)
        glat, glon = iw.grid_points(grid)
        f = lambda la, lo: 2.0 * lo * np.cos(np.radians(la)) - 3.0 * la + 1  # linear in the triangulation plane  # noqa: E731
        np.testing.assert_allclose(remap.apply(f(lat, lon)), f(glat, glon), atol=1e-6)
        self.assertTrue(np.allclose(remap.weights.sum(axis=1), 1.0))

    def test_points_outside_take_the_nearest_cell(self):
        grid = iw.Grid(west=0.0, north=2.0, dlon=1.0, dlat=1.0, width=4, height=3)  # lon 0…3, lat 0…2
        lat, lon = np.array([0.0, 0.0, 1.0, 1.0]), np.array([0.0, 1.0, 0.0, 1.0])  # covers only lon 0…1, lat 0…1
        out = iw.build_remap(lat, lon, grid).apply(np.array([1.0, 2.0, 3.0, 4.0]))
        self.assertEqual(out[1, 0], 3.0)  # lat 1, lon 0: a cell itself
        self.assertEqual(out[0, 3], 4.0)  # lat 2, lon 3: outside → nearest (lat 1, lon 1)
        self.assertEqual(out[2, 3], 2.0)  # lat 0, lon 3 → (lat 0, lon 1)

    def test_field_of_another_size_is_rejected(self):
        remap = iw.build_remap(np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0]), iw.Grid(0, 0, 1, 1, 1, 1))
        with self.assertRaises(iw.PipelineError):
            remap.apply(np.zeros(4))


class Build(unittest.TestCase):
    def build(self, out: Path, **kw):
        return iw.build_run(RUN, out, previous='2026101121', fetch=fake_fetch, grid=GRID, max_step=3, workers=2, **kw)

    def test_failed_decoding_never_publishes(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / 'latest.json').write_text('{"run": "2026101121"}')
            with self.assertRaises(iw.PipelineError):
                self.build(out, decoder=fake_decoder(fail=('PMSL', 2)))
            self.assertEqual(json.loads((out / 'latest.json').read_text())['run'], '2026101121', 'latest.json untouched')
            self.assertEqual(sorted(p.name for p in out.iterdir()), ['latest.json'], 'no partial run folder left')

    def test_file_of_another_step_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with self.assertRaisesRegex(iw.PipelineError, 'contains run'):
                self.build(out, decoder=fake_decoder(wrong_step=('U_10M', 1)))
            self.assertFalse((out / 'latest.json').exists())

    def test_field_on_another_grid_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(iw.PipelineError, 'grid differs'):
                self.build(Path(tmp), decoder=fake_decoder(other_grid='CLCT'))

    def test_missing_grid_coordinates_never_publish(self):
        def fetch(url):
            if '/CLAT/' in url:
                raise iw.PipelineError(f'not found: {url}')
            return fake_fetch(url)

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(iw.PipelineError, 'CLAT'):
                iw.build_run(RUN, Path(tmp), fetch=fetch, decoder=fake_decoder(), grid=GRID, max_step=3, workers=2)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_land_mask_on_another_grid_keeps_all_tiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.build(out, decoder=fake_decoder(other_grid='FR_LAND'))
            meta = json.loads((out / NAME / 'meta.json').read_text())
            self.assertEqual(len(meta['tiles']['index']), 6)
            self.assertFalse(meta['tiles']['landOnly'])

    def test_missing_file_never_publishes(self):
        def fetch(url):
            if '/CLCT/' in url and url.endswith('/PT002H00M.grib2'):
                raise iw.PipelineError(f'not found: {url}')
            return fake_fetch(url)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with self.assertRaises(iw.PipelineError):
                iw.build_run(RUN, out, fetch=fetch, decoder=fake_decoder(), grid=GRID, max_step=3, workers=2)
            self.assertEqual(list(out.iterdir()), [])

    def test_successful_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            stats = self.build(out, decoder=fake_decoder())
            latest = json.loads((out / 'latest.json').read_text())
            self.assertEqual(latest, {**latest, 'run': NAME, 'meta': f'{NAME}/meta.json', 'previous': '2026101121', 'runTime': '2026-10-12T00:00:00Z'})
            meta = json.loads((out / NAME / 'meta.json').read_text())
            self.assertEqual(sorted(meta['tiles']['index']), ['0_1', '1_0'], 'tiles without land are skipped')
            self.assertEqual(meta['tiles']['index']['1_0'], {'x0': 0, 'y0': 128, 'width': 128, 'height': 72, 'west': 0.0, 'east': 6.35, 'north': 53.6, 'south': 50.05})
            self.assertEqual((meta['map']['width'], meta['map']['height']), (150, 100))
            self.assertEqual([s['time'] for s in meta['steps']], ['2026-10-12T00:00:00Z', '2026-10-12T01:00:00Z', '2026-10-12T02:00:00Z', '2026-10-12T03:00:00Z'])
            self.assertEqual(stats.written_files, 4 * (1 + 2 * 2) + 1)

            m = np.asarray(Image.open(out / NAME / 'map' / 'step_002.png'))
            self.assertEqual(m.shape, (100, 150, 3))
            r = meta['encoding']['ranges']
            self.assertAlmostEqual(iw.decode(m[5, 5, 0], r['u']['min'], r['u']['max']), 3.0, delta=0.3)
            self.assertAlmostEqual(iw.decode(m[5, 5, 1], r['v']['min'], r['v']['max']), -4.0, delta=0.3)
            self.assertAlmostEqual(iw.decode(m[5, 5, 2], r['gust']['min'], r['gust']['max']), 7.0, delta=0.3)

            w0 = np.asarray(Image.open(out / NAME / 'tiles' / '1_0' / 'weather_000.png'))
            w2 = np.asarray(Image.open(out / NAME / 'tiles' / '1_0' / 'weather_002.png'))
            self.assertEqual(w2.shape, (72, 128, 4))
            self.assertAlmostEqual(iw.decode(w2[0, 0, 0], -40, 45), 15.0, delta=0.5)
            self.assertAlmostEqual(iw.decode(w0[0, 0, 1], 0, 20), 0.0, delta=0.1)
            self.assertAlmostEqual(iw.decode(w2[0, 0, 1], 0, 20), 0.5, delta=0.1, msg='mm/h, not accumulated')
            self.assertAlmostEqual(iw.decode(w2[0, 0, 3], 950, 1050), 1013.0, delta=0.5)


class TileLookup(unittest.TestCase):
    META = {
        'grid': {'west': -23.5, 'north': 70.5, 'dlon': 0.0625, 'dlat': 0.0625, 'width': 1377, 'height': 657},
        'tiles': {'size': 128, 'index': {'2_5': {}, '5_10': {}}},
    }

    def test_lookup_in_tile_without_land_is_none(self):
        # Berlin 52.52 N 13.405 E → grid x 590, y 288 → tile 2_4, which is not in this index
        self.assertIsNone(iw.tile_lookup(self.META, 52.52, 13.405))
        self.assertEqual(iw.tile_lookup({**self.META, 'tiles': {'size': 128, 'index': {'2_4': {}}}}, 52.52, 13.405), ('2_4', 78, 32))

    def test_lookup_in_indexed_tile(self):
        # tile 2_5 covers x 640…767, y 256…383; point x = 700, y = 300 → lon −23.5 + 700·0.0625 = 20.25, lat 70.5 − 18.75 = 51.75
        self.assertEqual(iw.tile_lookup(self.META, 51.75, 20.25), ('2_5', 60, 44))
        # nearest grid point: a bit off still rounds to the same pixel
        self.assertEqual(iw.tile_lookup(self.META, 51.75 + 0.03, 20.25 - 0.03), ('2_5', 60, 44))
        # south-east corner of the grid → last (partial) tile 5_10, pixel (96, 16)
        self.assertEqual(iw.tile_lookup(self.META, 29.5, 62.5), ('5_10', 96, 16))

    def test_lookup_outside_grid(self):
        self.assertIsNone(iw.tile_lookup(self.META, 75.0, 10.0))
        self.assertIsNone(iw.tile_lookup(self.META, 50.0, -40.0))

    def test_layout_matches_lookup(self):
        grid = iw.Grid(-23.5, 70.5, 0.0625, 0.0625, 1377, 657)
        index = iw.tile_layout(grid, 128, None)
        self.assertEqual(len(index), 11 * 6)
        self.assertEqual(index['5_10'], {'x0': 1280, 'y0': 640, 'width': 97, 'height': 17, 'west': 56.5, 'east': 62.5, 'north': 30.5, 'south': 29.5})
        meta = {'grid': grid.as_json(), 'tiles': {'size': 128, 'index': index}}
        for lat, lon in [(52.52, 13.405), (47.0, 11.0), (64.1, -21.9), (35.0, 33.0)]:
            tid, px, py = iw.tile_lookup(meta, lat, lon)
            t = index[tid]
            self.assertLess(abs(t['west'] + px * 0.0625 - lon), 0.0625 / 2 + 1e-9)
            self.assertLess(abs(t['north'] - py * 0.0625 - lat), 0.0625 / 2 + 1e-9)


if __name__ == '__main__':
    unittest.main()
