"""
Kernel-level checks of the GPU kernels against the CPU ones, on small arrays.

These run on a real GPU, or on a CPU through numba's CUDA simulator:

    NUMBA_ENABLE_CUDASIM=1 pytest tests/test_kernels.py
"""

import numpy as np
import pytest
from numba import cuda

from candies.featurize import (
    CPUCHUNK,
    cpuacc,
    cpuboxcarsize,
    cpucalcdd,
    cpucalcdmt,
    cpucalcdmtdirect,
    cpudmtacc,
    gpuboxcar,
    gpucalcdd,
    gpucalcdmt,
    gpucalcdmtdirect,
    gpuzeroof,
)

pytestmark = pytest.mark.skipif(
    not cuda.is_available(), reason="CUDA (or its simulator) is not available."
)


def cpuacc_(X, td, nty):
    # cpuacc() sizes the accumulator for 256 output samples.
    return cpuacc(X, td)[: nty * td]


@pytest.mark.parametrize("dtype", [np.uint8, np.float64])
@pytest.mark.parametrize("td", [1, 3])
def test_dd(dtype, td):
    rng = np.random.default_rng(td)
    nf, nt, fd, nty = 64, 100, 4, 20
    X = rng.integers(0, 256, size=(nf, nt)).astype(dtype)
    starts = rng.integers(0, nt, size=nf).astype(np.int32)

    Ycpu = np.zeros((nf // fd, nty), dtype=np.float32)
    cpucalcdd(Ycpu, X, starts, td, fd, cpuacc_(X, td, nty))

    Ygpu = cuda.device_array((nf // fd, nty), dtype=np.float32)  # type: ignore
    gpucalcdd[(1, 2), (32, 8)](  # type: ignore
        Ygpu, cuda.to_device(X), cuda.to_device(starts), td, fd, gpuzeroof(X)
    )
    assert np.array_equal(Ycpu, Ygpu.copy_to_host())


def refdmt(X, starts, td, nty):
    """
    Brute force: Y[kk, jj] = sum of X[ii, (starts[kk, ii] + jj * td + q) % nt]
    over channels ii and q in [0, td).
    """
    nt = X.shape[1]
    jj = (np.arange(nty)[:, None] * td + np.arange(td)[None, :]).ravel()
    Y = np.zeros((starts.shape[0], nty), dtype=np.float64)
    for kk in range(starts.shape[0]):
        for ii in range(X.shape[0]):
            Y[kk] += X[ii, (starts[kk, ii] + jj) % nt].reshape(nty, td).sum(axis=1)
    return Y.astype(np.float32)


@pytest.mark.parametrize("dtype", [np.uint8, np.float64])
@pytest.mark.parametrize("td", [1, 3])
def test_dmt(dtype, td):
    rng = np.random.default_rng(td)
    nf, nt, ndms, nty = 64, 100, 8, 20
    X = rng.integers(0, 256, size=(nf, nt)).astype(dtype)
    starts = rng.integers(0, nt, size=(ndms, nf)).astype(np.int32)
    ref = refdmt(X, starts, td, nty)

    # CPU, direct.
    Y = np.zeros((ndms, nty), dtype=np.float32)
    cpucalcdmtdirect(Y, X, starts, td, cpuacc_(X, td, nty))
    assert np.array_equal(Y, ref)

    # CPU, boxcar sums. The boxcar sums are periodic in nt, so wrapped
    # starts work as well as unwrapped ones.
    # Each chunk of CPUCHUNK channels has its own buffers.
    dtype_ = cpudmtacc(X, td)
    nchunks = -(-nf // CPUCHUNK)
    E = np.empty((nchunks, td, cpuboxcarsize(starts, td)), dtype=dtype_)
    Y = np.zeros((ndms, nty), dtype=np.float32)
    cpucalcdmt(Y, X, starts, td, E, np.empty((nchunks, ndms, nty), dtype=dtype_))
    assert np.array_equal(Y, ref)

    zero = gpuzeroof(X)
    Xd, Sd = cuda.to_device(X), cuda.to_device(starts)

    # GPU, direct.
    Yd = cuda.device_array((ndms, nty), dtype=np.float32)  # type: ignore
    gpucalcdmtdirect[(1, 1), (32, 8)](Yd, Xd, Sd, td, zero)  # type: ignore
    assert np.array_equal(Yd.copy_to_host(), ref)

    # GPU, boxcar sums, over several chunks of channels (the last one partial).
    nc = 24
    nm = (nt - 1) // td + nty
    Ed = cuda.device_array((nc, td, nm), dtype=zero.dtype)  # type: ignore
    Yd = cuda.to_device(np.zeros((ndms, nty), dtype=zero.dtype))
    for i0 in range(0, nf, nc):
        gpuboxcar[(-(-nm // 32), -(-nc // 8)), (32, 8)](Ed, Xd, i0, td, zero)  # type: ignore
        gpucalcdmt[(1, 1), (32, 8)](Yd, Ed, Sd, i0, nf, td)  # type: ignore
    assert np.array_equal(Yd.copy_to_host().astype(np.float32), ref)
