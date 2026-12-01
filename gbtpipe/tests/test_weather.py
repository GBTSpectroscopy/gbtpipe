"""Regression tests for gbtpipe.Weather caching.

Coefficient files are synthetic: each band's polynomial is a constant (c0)
plus a zero linear term, so the returned value is c0 interpolated in time.
Opacity values are ~0.1-0.4 and Tatm values ~250-280 K, so mixing them up
is obvious.
"""
import pytest

from gbtpipe.Weather import Weather

FREQ_HZ = 90e9  # W band -> coefficient index 3
HOUR = 1.0 / 24.0


class _NullLog:
    def doMessage(self, *args, **kwargs):
        pass


LOG = _NullLog()


def _line(mjd, c0):
    # same layout as Ron Maddalena's files: mjd {{c0 c1} rms} x 3 bands
    band = '{{%r 0.0} 0.0}' % c0
    return '%r %s %s %s\n' % (mjd, band, band, band)


def _write(path, entries):
    path.write_text(''.join(_line(m, v) for m, v in entries))


@pytest.fixture
def weatherdb(tmp_path, monkeypatch):
    """Two dated archive files plus a LATEST file, for Opacity and Tatm."""
    t0 = 61000.0
    files = {
        # dated archive: [61000, 61001)
        'avrg_61000_61001': [(t0, 0.10), (t0 + HOUR, 0.20), (t0 + 2 * HOUR, 0.30)],
        # dated archive: [61001, 61002)
        'avrg_61001_61002': [(t0 + 1, 0.40), (t0 + 1 + HOUR, 0.40)],
        # current file, no date suffix
        'avrg': [(t0 + 2, 0.15), (t0 + 2 + HOUR, 0.15)],
    }
    for suffix, entries in files.items():
        _write(tmp_path / ('CoeffsOpacityFreqList_%s.txt' % suffix), entries)
        _write(tmp_path / ('CoeffsTatmFreqList_%s.txt' % suffix),
               [(m, 250.0 + 100.0 * v) for m, v in entries])
    monkeypatch.setenv('GBTWEATHER', str(tmp_path))
    return t0


def _opacity(w, mjd, **kw):
    return w.retrieve_zenith_opacity(mjd, FREQ_HZ, log=LOG, request='Opacity', **kw)


def _tatm(w, mjd, **kw):
    return w.retrieve_zenith_opacity(mjd, FREQ_HZ, log=LOG, request='Tatm', **kw)


def test_interleaved_requests_tatm_first(weatherdb):
    """taubug.py: Tatm then Opacity on one instance used to give None."""
    w = Weather()
    mjds = [weatherdb + 0.25 * HOUR + i * 1e-5 for i in range(10)]
    for mjd in mjds:
        tatm = _tatm(w, mjd)
        tau = _opacity(w, mjd)
        assert tatm == pytest.approx(262.5, abs=0.01)
        assert tau == pytest.approx(0.125, abs=1e-4)


def test_interleaved_requests_opacity_first(weatherdb):
    """Opacity first used to make every later Tatm request return tau."""
    w = Weather()
    for i in range(10):
        mjd = weatherdb + 0.5 * HOUR + i * 1e-5
        assert _opacity(w, mjd) == pytest.approx(0.15, abs=1e-4)
        assert _tatm(w, mjd) == pytest.approx(265.0, abs=0.01)


def test_tatm_only_instance(weatherdb):
    """A Tatm-only instance used to return None after its first call."""
    w = Weather()
    for i in range(10):
        mjd = weatherdb + 0.5 * HOUR + i * 1e-5
        assert _tatm(w, mjd) == pytest.approx(265.0, abs=0.01)
        assert w.retrieve_Tatm(mjd, FREQ_HZ, log=LOG) == pytest.approx(265.0, abs=0.01)


def test_legacy_attributes_track_each_request(weatherdb):
    w = Weather()
    mjd = weatherdb + 0.5 * HOUR
    _tatm(w, mjd)
    _opacity(w, mjd)
    assert w.Tatm == pytest.approx(265.0, abs=0.01)
    assert w.zenith_opacity == pytest.approx(0.15, abs=1e-4)


def test_matches_forcecalc(weatherdb):
    """Cached results agree with forcecalc at the start of each entry window."""
    w = Weather()
    wf = Weather()
    for mjd in (weatherdb, weatherdb + HOUR):
        assert _opacity(w, mjd) == pytest.approx(_opacity(wf, mjd, forcecalc=True))
        assert _tatm(w, mjd) == pytest.approx(_tatm(wf, mjd, forcecalc=True))


def test_reloads_when_leaving_dated_archive_file(weatherdb):
    """db_time_range is a tuple; the old `is list` test never reloaded, so
    moving into the next dated file reused stale coefficients and crashed."""
    w = Weather()
    assert _opacity(w, weatherdb + 0.5 * HOUR) == pytest.approx(0.15, abs=1e-4)
    assert w.db_time_range == (61000, 61001)
    assert _opacity(w, weatherdb + 1 + 0.5 * HOUR) == pytest.approx(0.40, abs=1e-4)
    assert w.db_time_range == (61001, 61002)
    # and on into the LATEST file
    assert _opacity(w, weatherdb + 2 + 0.5 * HOUR) == pytest.approx(0.15, abs=1e-4)
    assert w.db_time_range == 'LATEST'


def test_unknown_request_returns_false(weatherdb):
    w = Weather()
    # no CoeffsBogus* files -> database lookup fails -> False, as before
    assert w.retrieve_zenith_opacity(weatherdb, FREQ_HZ, log=LOG, request='Bogus') is False
