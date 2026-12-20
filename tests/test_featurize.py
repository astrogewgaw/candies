from dataclasses import replace

import numpy as np
import pytest
from numba import cuda, njit

from candies.base import Candy, Slice
from candies.featurize import Featurizer, featurize, znorm


def test_cpu(datadir):
    sliced = Slice.load(datadir / "test.highres.h5")
    candy = Candy(
        wbin=1,
        dm=26.8,
        snr=1248.54053,
        t0=sliced.nt // 2 * sliced.dt,
    )
    candy.sliced = sliced
    candy.extras = sliced.extras
    candy = Featurizer["CPU"](candy)()
    refcandy = Candy.load(datadir / "test.h5")

    assert candy is not None
    assert candy.dedispersed is not None
    assert candy.dmtransform is not None
    assert refcandy.dedispersed is not None
    assert refcandy.dmtransform is not None
    assert np.allclose(candy.dedispersed.data, refcandy.dedispersed.data)
    assert np.allclose(candy.dmtransform.data, refcandy.dmtransform.data)


# The original brute-force kernels, kept as an oracle. They compute every
# output sample and then crop the central 256. The only change is that samples
# past `ntred * td` are dropped instead of being written out of bounds.


@njit(cache=True)
def oracledd(Y, X, shifts, td, fd):
    nf, nt = X.shape
    ntred = Y.shape[1]
    for ii in range(nf):
        for jj in range(nt):
            jjy = jj // td
            if jjy >= ntred:
                continue
            jjx = jj + shifts[ii]
            if jjx >= nt:
                jjx -= nt
            Y[ii // fd, jjy] += X[ii, jjx]


@njit(cache=True)
def oracledmt(Y, X, shifts, td):
    nf, nt = X.shape
    ndms, ntred = Y.shape
    for jj in range(nt):
        jjy = jj // td
        if jjy >= ntred:
            continue
        for kk in range(ndms):
            acc = 0.0
            for ii in range(nf):
                jjx = jj + shifts[kk, ii]
                if jjx >= nt:
                    jjx -= nt
                acc += X[ii, jjx]
            Y[kk, jjy] += acc


def oracle(f: Featurizer) -> tuple[np.ndarray, np.ndarray]:
    dd = np.zeros((f.nfred, f.ntred), dtype=np.float32)
    dmt = np.zeros((f.ndms, f.ntred), dtype=np.float32)
    oracledd(dd, f.data, f.shifts, f.td, f.fd)
    oracledmt(dmt, f.data, f.allshifts, f.td)
    c0 = f.ntred // 2 - 128
    return znorm(dd[:, c0 : c0 + 256]), znorm(dmt[:, c0 : c0 + 256])


def randomcandy(datadir, nt: int, wbin: int, dm: float, dtype=np.uint8) -> Candy:
    sliced = Slice.load(datadir / "test.highres.h5")
    rng = np.random.default_rng(nt + wbin)
    data = rng.integers(0, 256, size=(sliced.nf, nt)).astype(dtype)
    # Median-padded slices are float64, with values that are multiples of 0.5.
    if dtype == np.float64:
        data[:, : nt // 8] += 0.5
    sliced = replace(sliced, data=data, nt=nt, tend=nt * sliced.dt)
    candy = Candy(wbin=wbin, dm=dm, snr=10.0, t0=nt // 2 * sliced.dt)
    candy.sliced = sliced
    candy.extras = dict(sliced.extras)
    return candy


CASES = [
    # (nt, wbin, dm, dtype): includes nt % td != 0 (e.g. 1217 with td = 2, 4).
    # As for real slices, nt covers twice the sweep at the candidate's DM (about
    # 22.5 samples per unit DM here), so that every shift is below nt.
    (1216, 1, 26.8, np.uint8),
    (1217, 4, 20.0, np.uint8),
    (2049, 8, 40.0, np.uint8),
    (4099, 32, 80.0, np.uint8),
    (1301, 5, 25.0, np.float64),
]


@pytest.mark.parametrize(("nt", "wbin", "dm", "dtype"), CASES)
def test_cpu_oracle(datadir, nt, wbin, dm, dtype):
    candy = randomcandy(datadir, nt, wbin, dm, dtype)
    f = Featurizer["CPU"](candy, store=True)
    dd, dmt = oracle(f)
    out = f()
    assert out is not None
    assert out.dedispersed is not None
    assert out.dmtransform is not None
    assert np.array_equal(out.dedispersed.data, dd)
    assert np.array_equal(out.dmtransform.data, dmt)


@pytest.mark.skipif(not cuda.is_available(), reason="CUDA is not available.")
@pytest.mark.parametrize(("nt", "wbin", "dm", "dtype"), CASES)
def test_gpu_parity(datadir, nt, wbin, dm, dtype):
    cpu = Featurizer["CPU"](randomcandy(datadir, nt, wbin, dm, dtype), store=True)()
    gpu = Featurizer["GPU"](
        randomcandy(datadir, nt, wbin, dm, dtype), gpuid=0, store=True
    )()
    assert cpu is not None and gpu is not None
    assert cpu.dedispersed is not None and gpu.dedispersed is not None
    assert cpu.dmtransform is not None and gpu.dmtransform is not None
    assert np.allclose(cpu.dedispersed.data, gpu.dedispersed.data, atol=1e-5)
    assert np.allclose(cpu.dmtransform.data, gpu.dmtransform.data, atol=1e-5)


@pytest.mark.parametrize(("nt", "wbin", "dm", "dtype"), CASES)
@pytest.mark.parametrize("zoom", [True, False])
def test_gpu_layout(datadir, nt, wbin, dm, dtype, zoom):
    """
    The windows copied to the GPU, with starts relative to them, give the same
    sums as the whole slice. Checked with the CPU kernels, so it needs no GPU.
    """
    from candies.featurize import (
        compact,
        cpuacc,
        cpucalcdd,
        cpucalcdmtdirect,
        gpudtype,
        layout,
    )

    f = Featurizer["CPU"](randomcandy(datadir, nt, wbin, dm, dtype), zoom=zoom)
    lo, ntc = layout(f)
    assert ntc <= f.nt
    Xc = np.empty((f.nf, ntc), dtype=gpudtype(f.data))
    compact(Xc, f.data, lo)
    X = f.data.astype(Xc.dtype)
    s1 = ((np.int64(f.j0) + f.shifts - lo) % ntc).astype(np.int32)
    s2 = ((np.int64(f.j0) + f.allshifts - lo[None, :]) % ntc).astype(np.int32)
    for calc, sc, sx in [
        (
            lambda Y, X, s, acc: cpucalcdd(Y, X, s, f.td, f.fd, acc),
            s1,
            f.starts(f.shifts),
        ),
        (
            lambda Y, X, s, acc: cpucalcdmtdirect(Y, X, s, f.td, acc),
            s2,
            f.starts(f.allshifts),
        ),
    ]:
        Yc = np.zeros((256, 256), dtype=np.float32)
        Yx = np.zeros((256, 256), dtype=np.float32)
        calc(Yc, Xc, sc, cpuacc(Xc, f.td))
        calc(Yx, X, sx, cpuacc(X, f.td))
        assert np.array_equal(Yc, Yx)


@pytest.mark.skipif(not cuda.is_available(), reason="CUDA is not available.")
@pytest.mark.parametrize(("nt", "wbin", "dm", "dtype"), CASES)
@pytest.mark.parametrize("zoom", [True, False])
def test_gpu_starts(datadir, nt, wbin, dm, dtype, zoom):
    from candies.featurize import gpuselect, gpustarts, layout

    f = Featurizer["GPU"](randomcandy(datadir, nt, wbin, dm, dtype), gpuid=0, zoom=zoom)
    gpuselect(0)
    whole = (np.zeros(f.nf, dtype=np.int64), f.nt)
    for lo, ntc in [whole, layout(f)]:
        out = cuda.device_array((f.ndms, f.nf), dtype=np.int32)  # type: ignore
        gpustarts[(-(-f.nf // 128), f.ndms), (128, 1)](  # type: ignore
            out,
            cuda.to_device(f.dms),
            cuda.to_device(f.perdmshifts),
            f.j0,
            cuda.to_device(lo),
            ntc,
        )
        ref = (np.int64(f.j0) + f.allshifts - lo[None, :]) % ntc
        assert np.array_equal(out.copy_to_host(), ref)


@pytest.mark.parametrize(("nt", "wbin", "dm", "dtype"), CASES)
def test_cpu_threads(datadir, nt, wbin, dm, dtype):
    """
    The features do not depend on the number of threads the kernels use.
    """
    out = []
    for nthreads in (1, 3, 8):
        candy = randomcandy(datadir, nt, wbin, dm, dtype)
        c = Featurizer["CPU"](candy, store=True, nthreads=nthreads)()
        assert c is not None
        assert c.dedispersed is not None and c.dmtransform is not None
        out.append((c.dedispersed.data, c.dmtransform.data))
    for dd, dmt in out[1:]:
        assert np.array_equal(dd, out[0][0])
        assert np.array_equal(dmt, out[0][1])


@pytest.mark.skipif(not cuda.is_available(), reason="CUDA is not available.")
def test_gpu_threads(datadir):
    """
    GPU jobs run as threads sharing one CUDA context: featurizing several
    candidates at once on the GPU gives exactly the CPU's features.
    """
    from typing import cast

    from candies.base import Candies
    from candies.interfaces import Interface

    cases = CASES * 2
    gpu = featurize(
        Candies(items=[randomcandy(datadir, *case) for case in cases]),
        interface=cast(Interface, None),
        gpuid=0,
        njobs=4,
        store=True,
    )
    assert len(gpu) == len(cases)
    for candy, case in zip(gpu, cases):
        cpu = Featurizer["CPU"](randomcandy(datadir, *case), store=True)()
        assert cpu is not None
        assert candy.dedispersed is not None and cpu.dedispersed is not None
        assert candy.dmtransform is not None and cpu.dmtransform is not None
        assert np.allclose(candy.dedispersed.data, cpu.dedispersed.data, atol=1e-5)
        assert np.allclose(candy.dmtransform.data, cpu.dmtransform.data, atol=1e-5)
