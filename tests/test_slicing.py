"""
Slices are time-major views of the data file, and the featurizers gather only
the windows they read. These tests check that neither changes the features.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from astropy.coordinates import Angle
from priwo import readfil, writefil, writehdr

from candies.base import Candies, CandiesError, Candy, Slice, sigprocangle
from candies.featurize import Featurizer, compact
from candies.interfaces import FileInterface


@pytest.mark.parametrize("parallel", [True, False])
@pytest.mark.parametrize("timemajor", [True, False])
def test_compact_strided(parallel, timemajor):
    """
    The gather reads a time-major block through its (nf, nt) view (or a
    channel-major array), with windows that wrap around the end, on numba's
    threads or on the calling thread.
    """
    rng = np.random.default_rng(0)
    nt, nf, ntc = 1000, 300, 700
    T = rng.integers(0, 256, size=(nt, nf), dtype=np.uint8)
    X = T.T if timemajor else np.ascontiguousarray(T.T)
    lo = rng.integers(0, 3 * nt, size=nf).astype(np.int64)
    out = np.empty((nf, ntc), dtype=np.float32)
    compact(out, X, lo, parallel=parallel)
    w = np.arange(ntc)
    ref = np.stack([T[(lo[ii] + w) % nt, ii] for ii in range(nf)])
    assert np.array_equal(out, ref)


@pytest.mark.parametrize("zoom", [True, False])
@pytest.mark.parametrize(
    ("nt", "wbin", "dm", "dtype"),
    [
        (1216, 1, 26.8, np.uint8),
        (1217, 4, 20.0, np.uint8),
        (4099, 32, 80.0, np.uint8),
        (1301, 5, 25.0, np.float64),
    ],
)
def test_cpu_views(datadir, nt, wbin, dm, dtype, zoom):
    """
    Features from a time-major view equal those from a C-contiguous slice.
    """
    sliced = Slice.load(datadir / "test.highres.h5")
    rng = np.random.default_rng(nt + wbin)
    data = rng.integers(0, 256, size=(sliced.nf, nt)).astype(dtype)
    if dtype == np.float64:
        data[:, : nt // 8] += 0.5

    def features(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s = replace(sliced, data=X, nt=nt, tend=nt * sliced.dt)
        candy = Candy(wbin=wbin, dm=dm, snr=10.0, t0=nt // 2 * sliced.dt)
        candy.sliced = s
        out = Featurizer["CPU"](candy, zoom=zoom, store=True)()
        assert out is not None
        assert out.dedispersed is not None and out.dmtransform is not None
        return out.dedispersed.data, out.dmtransform.data

    a = features(np.ascontiguousarray(data))
    b = features(np.ascontiguousarray(data.T).T)
    assert np.array_equal(a[0], b[0])
    assert np.array_equal(a[1], b[1])


@pytest.fixture
def filfile(datadir, tmp_path) -> tuple[Path, Slice]:
    """
    A filterbank file holding the test slice (4096 channels, 1216 samples).
    """
    s = Slice.load(datadir / "test.highres.h5")
    fn = tmp_path / "test.fil"
    meta = {
        "telescope_id": 7,
        "machine_id": 7,
        "data_type": 1,
        "nifs": 1,
        "nbits": 8,
        "nchans": s.nf,
        "fch1": float(s.fh),
        "foff": -float(s.df),
        "tsamp": float(s.dt),
        "tstart": 60000.0,
        "source_name": "TEST",
    }
    writehdr(meta, fn)
    with open(fn, "ab") as fp:
        np.ascontiguousarray(s.data.T).tofile(fp)
    return fn, s


# Candidates whose windows lie inside the file, run past its start, run past
# its end, and run past both (the slice has 1216 samples of 1.31 ms).
WINDOWS = [(0.8, 26.8), (0.05, 26.8), (1.55, 26.8), (0.8, 60.0)]


@pytest.mark.parametrize(("t0", "dm"), WINDOWS)
@pytest.mark.parametrize("wbin", [1, 8])
def test_sigproc_slices(filfile, t0, dm, wbin):
    """
    SIGPROC slices hold the file's samples, padded with per-channel medians
    as before. Padding is now float32 rather than float64, which must not
    change the features.
    """
    fn, s = filfile
    face = FileInterface["sigproc"].load(fn=fn)
    candy = face.slice(Candy(wbin=wbin, dm=dm, snr=10.0, t0=t0))
    new = candy.sliced
    assert new is not None
    X = new.data

    # The old construction: the available samples in place, and the median
    # of each channel's available samples elsewhere, in float64.
    n0 = round(new.tbeg / s.dt)
    a, b = max(n0, 0), min(n0 + new.nt, s.nt)
    ref = np.empty((s.nf, new.nt), dtype=np.float64)
    ref[:] = np.median(s.data[:, a:b], axis=1)[:, None]
    ref[:, a - n0 : b - n0] = s.data[:, a:b]
    padded = (a - n0 > 0) or (b - n0 < new.nt)
    assert X.dtype == (np.float32 if padded else np.uint8)
    assert np.array_equal(X, ref)

    def features(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c = Candy(wbin=wbin, dm=dm, snr=10.0, t0=t0)
        c.sliced = replace(new, data=data)
        out = Featurizer["CPU"](c, store=True)()
        assert out is not None
        assert out.dedispersed is not None and out.dmtransform is not None
        return out.dedispersed.data, out.dmtransform.data

    got, want = features(X), features(ref)
    assert np.array_equal(got[0], want[0])
    assert np.array_equal(got[1], want[1])


@pytest.mark.parametrize("n", [1, 2, 7, 1000, 1001])
def test_medians(n):
    """
    The counting median of 8-bit blocks equals numpy's, for odd and even n.
    """
    from candies.interfaces.base import medians

    rng = np.random.default_rng(n)
    ranges = [
        (np.uint8, 0, 255),
        (np.int8, -128, 127),
        (np.uint16, 0, 65535),
        (np.float32, -100, 100),
    ]
    for dtype, lo, hi in ranges:
        block = rng.integers(lo, hi, size=(n, 130), endpoint=True).astype(dtype)
        assert np.array_equal(medians(block), np.median(block, axis=0)), dtype
        assert np.array_equal(medians(block[:, ::2]), np.median(block[:, ::2], axis=0))


def test_save_roundtrip(datadir, tmp_path):
    """
    A saved candidate loads back with the same features and attributes, and
    with the compression of `candies.base.COMPRESSION`.
    """
    import h5py

    from candies.base import COMPRESSION

    sliced = Slice.load(datadir / "test.highres.h5")
    candy = Candy(wbin=1, dm=26.8, snr=1248.54053, t0=sliced.nt // 2 * sliced.dt)
    candy.sliced = sliced
    candy.extras = dict(sliced.extras)
    candy = Featurizer["CPU"](candy)()
    assert candy is not None
    assert candy.dedispersed is not None and candy.dmtransform is not None
    candy.save(fn=tmp_path)
    fn = tmp_path / f"{candy.id}.h5"
    back = Candy.load(fn)
    assert back.dedispersed is not None and back.dmtransform is not None
    assert np.array_equal(back.dedispersed.data, candy.dedispersed.data)
    assert np.array_equal(back.dmtransform.data, candy.dmtransform.data)
    assert (back.dm, back.t0, back.wbin, back.snr) == (
        candy.dm,
        candy.t0,
        candy.wbin,
        candy.snr,
    )
    with h5py.File(fn) as f:
        for name in ("data_freq_time", "data_dm_time"):
            ds = f[name]
            assert isinstance(ds, h5py.Dataset)
            assert ds.compression == COMPRESSION["compression"]
            assert ds.compression_opts == COMPRESSION["compression_opts"]
            assert ds.shuffle


def test_save_formats(tmp_path):
    """
    Candidates are saved by suffix, and unsupported formats are refused.
    """
    candies = Candies(items=[Candy(wbin=1, dm=26.8, snr=10.0, t0=0.8)])
    fn = tmp_path / "cands.csv"
    candies.save(fn)
    assert [c.dm for c in Candies.load(fn)] == [26.8]
    for suffix in (".singlepulse", ".xyz"):
        with pytest.raises(CandiesError):
            candies.save(tmp_path / f"cands{suffix}")


def test_ascending_sigproc(filfile, tmp_path):
    """
    Filterbank files whose channels ascend in frequency are refused.
    """
    fn, _ = filfile
    meta, data = readfil(fn)
    bad = tmp_path / "ascending.fil"
    writefil({**meta, "foff": abs(meta["foff"])}, data, bad)
    with pytest.raises(CandiesError, match="DESCENDING"):
        FileInterface["sigproc"].load(fn=bad)
    with pytest.raises(CandiesError, match="DESCENDING"):
        Slice.load(bad)


@pytest.mark.parametrize("t0", [0.8, 0.05])
def test_ascending_gmrt(datadir, tmp_path, t0):
    """
    Raw GMRT files give the same slices and features in either channel order.
    """
    s = Slice.load(datadir / "test.highres.h5")
    out = []
    for name, f0, df, data in [
        ("down", s.fh, -s.df, s.data),
        ("up", s.fh - (s.nf - 1) * s.df, s.df, s.data[::-1]),
    ]:
        fn = tmp_path / f"{name}.raw"
        np.ascontiguousarray(data.T).tofile(fn)
        fn.with_suffix(".hdr").write_text(
            f"Date : 01/01/2025\nUTC : 00:00:00.000\nCoordinates : 03:32:59, 54:34:43\n"
            f"Num Channels : {s.nf}\nChannel width : {df}\nFrequency Ch.1 : {f0}\n"
            f"Num bits/sample : 8\nSampling Time : {s.dt * 1e6}\n"
        )
        face = FileInterface["gmrt"].load(fn=fn)
        candy = face.slice(Candy(wbin=1, dm=26.8, snr=10.0, t0=t0))
        assert candy.sliced is not None
        X = candy.sliced.data
        candy = Featurizer["CPU"](candy)()
        assert candy is not None
        assert candy.dedispersed is not None and candy.dmtransform is not None
        out.append((X, candy.dedispersed.data, candy.dmtransform.data))
    assert np.array_equal(out[0][0], out[1][0])
    assert np.allclose(out[0][1], out[1][1], atol=1e-5)
    assert np.allclose(out[0][2], out[1][2], atol=1e-5)


@pytest.mark.parametrize("nf", [128, 300])
def test_channel_count(datadir, nf):
    s = Slice.load(datadir / "test.highres.h5")
    candy = Candy(wbin=1, dm=26.8, snr=10.0, t0=0.8)
    candy.sliced = replace(s, data=s.data[:nf], nf=nf)
    with pytest.raises(CandiesError, match="MULTIPLE OF 256"):
        Featurizer["CPU"](candy)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32, np.float64])
def test_store_fil(datadir, tmp_path, dtype):
    """
    Slices survive a round trip through `.fil`, whatever their `nbits` says.
    """
    s = Slice.load(datadir / "test.highres.h5")  # RA and DEC in radians.
    data = s.data.astype(dtype)
    if np.issubdtype(dtype, np.floating):
        data += 0.5
    fn = tmp_path / "out.fil"
    replace(s, data=data, extras={**s.extras, "begmjd": 60000.5}).store(fn)
    back = Slice.load(fn)
    assert np.array_equal(back.data, data)
    assert (back.fh, back.df, back.dt) == (s.fh, s.df, s.dt)
    assert back.fl == pytest.approx(s.fl)
    assert back.extras["tstart"] == 60000.5
    for key, angle, unit in [("src_raj", "ra", "hourangle"), ("src_dej", "dec", "deg")]:
        ref = Angle(s.extras[angle], "rad").to_string(unit=unit, sep="", pad=True)
        assert back.extras[key] == pytest.approx(float(ref), abs=1e-3)


def test_sigprocangle():
    assert sigprocangle("03h32m59.4s", 1) == pytest.approx(33259.4)
    assert sigprocangle("-0.0d-5.0m-3.2s", 1) == pytest.approx(-503.2)
    assert sigprocangle(-np.pi / 4, 180 / np.pi) == pytest.approx(-450000.0)
    assert sigprocangle(np.pi, 12 / np.pi) == pytest.approx(120000.0)


def test_no_datafile(tmp_path, monkeypatch):
    """
    Candidates that name no data file are skipped with a warning.
    """
    from candies.app import datafiles
    from candies.logging import log

    warnings = []
    monkeypatch.setattr(log, "warning", warnings.append, raising=False)
    named = Candy(wbin=1, dm=1.0, snr=10.0, t0=0.8, extras={"datafile": "a.fil"})
    unnamed = Candy(wbin=1, dm=2.0, snr=10.0, t0=0.8)
    candies = Candies(items=[named, unnamed])
    assert [fn for fn, _ in datafiles.bydatafile(candies)] == ["a.fil"]
    assert len(warnings) == 1 and "1 of 2" in warnings[0]
    groups = dict(datafiles.bydatafile(candies, tmp_path / "b.fil"))
    assert set(groups) == {"a.fil", str(tmp_path / "b.fil")}
    assert len(warnings) == 1
