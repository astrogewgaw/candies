"""
Benchmarks for featurization.

Only the public API (`Featurizer[...]`, its properties and `znorm`) is used, so
that the same benchmarks run on every commit, however the kernels are laid out
internally.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np

from candies.base import Candy, Slice
from candies.featurize import Featurizer, znorm

DATADIR = Path(__file__).resolve().parents[1] / "tests" / "data"

# Dispersion delay across the test band, in samples per unit DM.
KDM = 4.1488064239e3 * (300.0244140625**-2 - 500.0**-2) / 0.00131072


def makecandy(nt: int, wbin: int) -> Candy:
    """
    Build a candidate with a slice of `nt` samples. The real test slice is used
    when `nt` matches it; otherwise random 8-bit data with the same header, at a
    DM whose sweep fills most of the window.
    """
    sliced = Slice.load(DATADIR / "test.highres.h5")
    if nt == sliced.nt:
        dm = 26.8
    else:
        rng = np.random.default_rng(42)
        data = rng.integers(0, 256, size=(sliced.nf, nt), dtype=np.uint8)
        sliced = replace(sliced, data=data, nt=nt, tend=nt * sliced.dt)
        dm = 0.8 * nt / KDM
    candy = Candy(wbin=wbin, dm=dm, snr=10.0, t0=nt // 2 * sliced.dt)
    candy.sliced = sliced
    candy.extras = dict(sliced.extras)
    return candy


class CPUFeaturize:
    params = ([1216, 8192, 32768], [1, 8, 32])
    param_names = ("nt", "wbin")

    number = 1
    rounds = 1
    repeat = (1, 3, 60.0)
    timeout = 900
    warmup_time = 0

    kind = "CPU"
    gpuid = -1

    def setup(self, nt, wbin):
        self.candy = makecandy(nt, wbin)
        self.featurizer = Featurizer[self.kind](
            self.candy, gpuid=self.gpuid, store=True
        )
        # Real slices always hold at least 256 downsampled samples.
        if self.featurizer.ntred < 256:
            raise NotImplementedError
        # Compile (or load from numba's cache) on a small slice first, so
        # compile time is never measured.
        Featurizer[self.kind](makecandy(1216, 1), gpuid=self.gpuid, store=True)()

    def time_featurize(self, nt, wbin):
        self.featurizer()

    def peakmem_featurize(self, nt, wbin):
        self.featurizer()


class GPUFeaturize(CPUFeaturize):
    kind = "GPU"
    gpuid = 0

    def setup(self, nt, wbin):
        from numba import cuda

        if not cuda.is_available():
            raise NotImplementedError
        super().setup(nt, wbin)


class Stages:
    def setup(self):
        self.featurizer = Featurizer["CPU"](makecandy(1216, 1), store=True)
        self.image = np.random.default_rng(42).normal(size=(256, 256))

    def time_allshifts(self):
        _ = self.featurizer.allshifts

    def time_znorm(self):
        znorm(self.image)
