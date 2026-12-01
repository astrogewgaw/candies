"""
Kernel-level checks of the GPU kernels against the CPU ones, on small arrays.

These run on a real GPU, or on a CPU through numba's CUDA simulator:

    NUMBA_ENABLE_CUDASIM=1 pytest tests/test_kernels.py
"""

import numpy as np
import pytest
from numba import cuda

from candies.featurize import (
    cpuacc,
    cpucalcdd,
    cpucalcdmt,
    gpucalcdd,
    gpucalcdmt,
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

    Ygpu = cuda.device_array((nf // fd, nty), dtype=np.float32)
    gpucalcdd[(1, 2), (32, 8)](
        Ygpu, cuda.to_device(X), cuda.to_device(starts), td, fd, gpuzeroof(X)
    )
    assert np.array_equal(Ycpu, Ygpu.copy_to_host())


@pytest.mark.parametrize("dtype", [np.uint8, np.float64])
@pytest.mark.parametrize("td", [1, 3])
def test_dmt(dtype, td):
    rng = np.random.default_rng(td)
    nf, nt, ndms, nty = 64, 100, 8, 20
    X = rng.integers(0, 256, size=(nf, nt)).astype(dtype)
    starts = rng.integers(0, nt, size=(ndms, nf)).astype(np.int32)

    Ycpu = np.zeros((ndms, nty), dtype=np.float32)
    cpucalcdmt(Ycpu, X, starts, td, cpuacc_(X, td, nty))

    Ygpu = cuda.device_array((ndms, nty), dtype=np.float32)
    gpucalcdmt[(1, 1), (32, 8)](
        Ygpu, cuda.to_device(X), cuda.to_device(starts), td, gpuzeroof(X)
    )
    assert np.array_equal(Ycpu, Ygpu.copy_to_host())
