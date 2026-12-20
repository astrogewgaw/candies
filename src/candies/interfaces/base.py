from abc import abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from autoregistry import Registry
from numba import njit
from typing_extensions import Self

from candies.base import Candy


@njit(cache=True, boundscheck=False)
def medians8(T: np.ndarray) -> np.ndarray:
    """
    Each channel's median of a time-major (n, nf) block of uint8 data, from
    counts of its 256 values: for an even n, the mean of the two middle values,
    exactly as `np.median` gives. The rows are read in order, 64 channels (one
    cache line) at a time.
    """
    n, nf = T.shape
    out = np.empty(nf, dtype=np.float64)
    k1, k2 = (n - 1) // 2, n // 2
    for c0 in range(0, nf, 64):
        c1 = min(c0 + 64, nf)
        counts = np.zeros((c1 - c0, 256), dtype=np.int64)
        for r in range(n):
            for c in range(c0, c1):
                counts[c - c0, T[r, c]] += 1
        for c in range(c0, c1):
            cum, a, b = 0, -1, -1
            for v in range(256):
                cum += counts[c - c0, v]
                if (a < 0) and (cum > k1):
                    a = v
                if cum > k2:
                    b = v
                    break
            out[c] = (a + b) / 2.0
    return out


def medians(block: np.ndarray) -> np.ndarray:
    """
    Each channel's median of a time-major (n, nf) block.
    """
    if block.dtype == np.uint8:
        return medians8(np.ascontiguousarray(block))
    return np.median(np.ascontiguousarray(block.T), axis=1)


def padded(block: np.ndarray, nr: int, n0: int) -> np.ndarray:
    """
    A time-major (nr, nf) array holding the (n, nf) `block` from sample n0 on,
    with each channel's median everywhere else. Medians of integer data of up
    to 16 bits are whole or half integers, exact in float32; anything else is
    padded in float64, so the features do not depend on the padding type.
    """
    small = np.issubdtype(block.dtype, np.integer) and block.dtype.itemsize <= 2
    out = np.empty((nr, block.shape[1]), dtype=np.float32 if small else np.float64)
    out[:] = medians(block)
    out[n0 : n0 + block.shape[0]] = block
    return out


@dataclass
class Interface(Registry, recursive=False, suffix="Interface"):
    nf: int
    nt: int
    df: float
    dt: float
    fh: float
    nbits: int
    extras: dict

    @property
    def bw(self) -> float:
        return self.nf * self.df

    @property
    def fl(self) -> float:
        return self.fh - self.bw + (0.5 * self.df)

    def window(self, candy: Candy) -> tuple[int, int]:
        """
        First sample N0 and length NR of a candidate's slice: the dispersion
        sweep plus the burst width on either side, widened (about its centre)
        to at least 256 samples after downsampling by wbin // 2. N0 can be
        negative, and N0 + NR can run past the end of the data: such slices
        are padded with per-channel medians (see `padded`).
        """
        width = candy.wbin * self.dt
        maxdelay = 4.1488064239e3 * candy.dm * (self.fl**-2 - self.fh**-2)
        tbeg, tend = candy.t0 - maxdelay - width, candy.t0 + maxdelay + width
        Nbeg, Nend = int(tbeg / self.dt), int(tend / self.dt)
        NR = Ncount = Nend - Nbeg
        if (candy.wbin > 2) and (NR // (candy.wbin // 2) < 256):
            NR = 256 * candy.wbin // 2
        NR = max(NR, 256)
        return Nbeg - (NR - Ncount) // 2, NR

    @abstractmethod
    def slice(self, candy: Candy) -> Candy:
        pass


@dataclass
class FileInterface(Interface, suffix="File"):
    fn: str | Path

    @classmethod
    @abstractmethod
    def load(cls, fn: str | Path) -> Self:
        pass


@dataclass
class LiveInterface(Interface, suffix="Live"):
    @classmethod
    @abstractmethod
    def load(cls) -> Self:
        pass


__all__ = ["FileInterface", "Interface", "LiveInterface", "medians", "padded"]
