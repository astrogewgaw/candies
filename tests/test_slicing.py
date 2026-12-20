"""
Slices are time-major views of the data file, and the featurizers gather only
the windows they read. These tests check that neither changes the features.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from priwo import writehdr

from candies.base import Candy, Slice
from candies.featurize import Featurizer, compact
from candies.interfaces import FileInterface


def test_compact_strided():
    """
    The gather reads a time-major block through its (nf, nt) view, with
    windows that wrap around the end.
    """
    rng = np.random.default_rng(0)
    nt, nf, ntc = 1000, 300, 700
    T = rng.integers(0, 256, size=(nt, nf), dtype=np.uint8)
    lo = rng.integers(0, 3 * nt, size=nf).astype(np.int64)
    out = np.empty((nf, ntc), dtype=np.float32)
    compact(out, T.T, lo)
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
