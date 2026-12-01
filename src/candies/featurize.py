from abc import abstractmethod
from dataclasses import dataclass
from typing import cast

import numpy as np
from autoregistry import Registry
from joblib import Parallel, delayed
from numba import cuda, njit
from scipy.signal import detrend

from candies.base import (
    Candies,
    CandiesError,
    Candy,
    Dedispersed,
    DMTransform,
    Slice,
)
from candies.interfaces import Interface
from candies.logging import log


def znorm(X: np.ndarray) -> np.ndarray:
    # Normalise in float64 and return float32. `detrend` goes through LAPACK,
    # whose OpenBLAS kernels differ by CPU. In float32 that changes the output
    # by up to ~2e-5; in float64 the difference vanishes when rounding to
    # float32, so the features are the same on every CPU.
    X = X.astype(np.float64)
    X = np.nan_to_num(X)
    X = detrend(X)
    X = X - np.median(X)
    X = X / np.std(X)
    X = np.nan_to_num(X)
    return X.astype(np.float32)


@dataclass
class Featurizer(Registry, recursive=False, suffix="Featurizer"):
    candy: Candy
    gpuid: int = -1
    zoom: bool = True
    store: bool = False
    snratio: float = 0.1
    interface: Interface | None = None

    @property
    def sliced(self) -> Slice:
        if (self.candy.sliced is None) and (self.interface is None):
            raise CandiesError("NO INTERFACE OR DATA PROVIDED. ABORT.")
        return (
            self.candy.sliced
            if self.candy.sliced is not None
            else cast(Slice, cast(Interface, self.interface).slice(self.candy).sliced)
        )

    @property
    def data(self) -> np.ndarray:
        return self.sliced.data

    @property
    def nf(self) -> int:
        return self.data.shape[0]

    @property
    def nt(self) -> int:
        return self.data.shape[1]

    @property
    def fh(self) -> float:
        return self.sliced.fh

    @property
    def fl(self) -> float:
        return self.sliced.fl

    @property
    def bw(self) -> float:
        return self.sliced.bw

    @property
    def dt(self) -> float:
        return self.sliced.dt

    @property
    def dm(self) -> float:
        return self.candy.dm

    @property
    def t0(self) -> float:
        return self.candy.t0

    @property
    def wbin(self) -> int:
        return self.candy.wbin

    @property
    def snr(self) -> float:
        return self.candy.snr

    @property
    def ndms(self) -> int:
        return 256

    @property
    def deltadm(self) -> float:
        if self.zoom and (
            (
                deltadm := np.sqrt(np.pi)
                * (0.5 * (self.fh + self.fl)) ** 3
                * (self.wbin * self.dt)
                / (1382 * self.snratio * self.bw)
            )
            < self.dm
        ):
            return deltadm
        return self.dm

    @property
    def lodm(self) -> float:
        return self.dm - self.deltadm

    @property
    def hidm(self) -> float:
        return self.dm + self.deltadm

    @property
    def ddm(self) -> float:
        return (self.hidm - self.lodm) / (self.ndms - 1)

    # The shifts are truncated to integers, so a last-bit change in their
    # arithmetic moves some of them by a sample. They are therefore computed in
    # float64 using only +, -, * and /, which IEEE 754 rounds correctly on every
    # CPU. (`x**-2` goes through `power`, whose SIMD implementations can differ
    # in the last bit between CPUs.)

    @property
    def dms(self) -> np.ndarray:
        return np.linspace(self.lodm, self.hidm, self.ndms, dtype=np.float64)

    @property
    def freqs(self) -> np.ndarray:
        return np.linspace(self.fh, self.fl, self.nf, dtype=np.float64)

    @property
    def perdmshifts(self) -> np.ndarray:
        fh = float(self.fh)
        return (
            4.1488064239e3
            * (1.0 / (self.freqs * self.freqs) - 1.0 / (fh * fh))
            / self.dt
        )

    @property
    def shifts(self) -> np.ndarray:
        return (self.dm * self.perdmshifts).astype(np.int32)

    @property
    def allshifts(self) -> np.ndarray:
        return (self.dms[:, None] * self.perdmshifts[None, :]).astype(np.int32)

    @property
    def td(self) -> int:
        return 1 if self.wbin < 3 else int(self.wbin / 2)

    @property
    def fd(self) -> int:
        return int(self.nf / 256)

    @property
    def nfred(self) -> int:
        return int(self.nf / self.fd)

    @property
    def ntred(self) -> int:
        return int(self.nt / self.td)

    @property
    def j0(self) -> int:
        """
        First full-resolution sample of the central 256 output samples.
        """
        return (self.ntred // 2 - 128) * self.td

    def starts(self, shifts: np.ndarray) -> np.ndarray:
        """
        Wrapped index of the first sample of the output window, per shift.
        """
        return (np.int32(self.j0) + shifts) % np.int32(self.nt)

    @abstractmethod
    def run(self) -> Candy:
        pass

    def __call__(self) -> Candy | None:
        try:
            self.candy = self.run()
        except Exception as ex:  # noqa: BLE001
            log.error(f"Featurization failed for {self.candy.id}. ERROR: {ex!r}.")
            return None
        else:
            log.info(f"Featurization succeeded for {self.candy.id}.")
            return self.candy


# All kernels compute only the 256 output samples that are kept: output
# column `jjy` sums the full-resolution samples `j0 + jjy * td + [0, td)`, where
# `j0 = (ntred // 2 - 128) * td`. Shifted indices wrap around, as `np.roll`
# would. The kernels take `starts = (j0 + shifts) % nt`, precomputed on the
# host by `Featurizer.starts`.


@njit(cache=True, fastmath=True, boundscheck=False, error_model="numpy")
def cpuaddrow(acc, X, ii, a):
    """
    acc[jw] += X[ii, (a + jw) % nt], for jw in [0, len(acc)) and 0 <= a < nt,
    as at most two contiguous runs. The runs are indexed through slices, so
    numba emits no negative-index checks and LLVM can vectorise the loops.
    """
    nt = X.shape[1]
    nw = acc.shape[0]
    n1 = min(nw, nt - a)
    acc1 = acc[:n1]
    row1 = X[ii, a : a + n1]
    for jw in range(n1):
        acc1[jw] += row1[jw]
    acc2 = acc[n1:]
    row2 = X[ii, : nw - n1]
    for jw in range(nw - n1):
        acc2[jw] += row2[jw]


@njit(cache=True, fastmath=True, boundscheck=False, error_model="numpy")
def cpufold(Y, kk, acc, td):
    """
    Y[kk, jjy] += sum(acc[jjy * td : (jjy + 1) * td]).
    """
    for jjy in range(Y.shape[1]):
        tot = 0.0
        for qq in range(td):
            tot += acc[jjy * td + qq]
        Y[kk, jjy] += tot


@njit(cache=True, fastmath=True, boundscheck=False, error_model="numpy")
def cpucalcdd(Y, X, starts, td, fd, acc):
    nf = min(X.shape[0], Y.shape[0] * fd)
    for ii in range(nf):
        if ii % fd == 0:
            acc[:] = 0
        cpuaddrow(acc, X, ii, starts[ii])
        if (ii % fd == fd - 1) or (ii == nf - 1):
            cpufold(Y, ii // fd, acc, td)


@njit(cache=True, fastmath=True, boundscheck=False, error_model="numpy")
def cpucalcdmt(Y, X, starts, td, acc):
    nf = X.shape[0]
    for kk in range(Y.shape[0]):
        acc[:] = 0
        for ii in range(nf):
            cpuaddrow(acc, X, ii, starts[kk, ii])
        cpufold(Y, kk, acc, td)


def cpuacc(X: np.ndarray, td: int) -> np.ndarray:
    """
    Row accumulator for the CPU kernels. Sums of up to 4096 8-bit samples are
    exact in float32 (< 2**24), so the cheaper type is used for them. Anything
    else is accumulated in float64.
    """
    dtype = np.float32 if X.dtype.itemsize == 1 else np.float64
    return np.zeros(256 * td, dtype=dtype)


# The GPU kernels use one thread per output pixel, with no atomics. `jjy` is the
# grid's x-dimension, so neighbouring threads read neighbouring samples. `zero`
# is a scalar of the accumulator type: float32 for 8-bit data (much faster than
# float64 on most GPUs), float64 otherwise.


@cuda.jit(cache=True, fastmath=True)
def gpucalcdd(Y, X, starts, td, fd, zero):
    nf = X.shape[0]
    nt = X.shape[1]
    jjy, iiy = cuda.grid(2)  # type: ignore
    if (iiy < Y.shape[0]) and (jjy < Y.shape[1]):
        acc = zero
        for ff in range(fd):
            ii = iiy * fd + ff
            if ii < nf:
                jj = starts[ii] + jjy * td
                for qq in range(td):
                    jjx = jj + qq
                    if jjx >= nt:
                        jjx -= nt
                    acc += X[ii, jjx]
        Y[iiy, jjy] = acc


@cuda.jit(cache=True, fastmath=True)
def gpucalcdmt(Y, X, starts, td, zero):
    nf = X.shape[0]
    nt = X.shape[1]
    jjy, kk = cuda.grid(2)  # type: ignore
    if (kk < Y.shape[0]) and (jjy < Y.shape[1]):
        acc = zero
        for ii in range(nf):
            jj = starts[kk, ii] + jjy * td
            for qq in range(td):
                jjx = jj + qq
                if jjx >= nt:
                    jjx -= nt
                acc += X[ii, jjx]
        Y[kk, jjy] = acc


def gpuzeroof(X: np.ndarray) -> np.float32 | np.float64:
    return np.float32(0) if X.dtype.itemsize == 1 else np.float64(0)


def gpudata(X: np.ndarray) -> np.ndarray:
    """
    Data to copy to the GPU: integer samples keep their (small) dtype, anything
    else (e.g. median-padded float64 slices) is sent as float32.
    """
    if np.issubdtype(X.dtype, np.integer):
        return np.ascontiguousarray(X)
    return np.ascontiguousarray(X, dtype=np.float32)


_gpuid: int | None = None


def gpuselect(gpuid: int) -> None:
    """
    Select a GPU once per process and keep its context alive, instead of
    creating and destroying a context for every candidate.
    """
    global _gpuid
    if _gpuid != gpuid:
        if _gpuid is not None:
            cuda.close()
        cuda.select_device(gpuid)
        _gpuid = gpuid


@dataclass
class CPUFeaturizer(Featurizer):
    def run(self) -> Candy:
        ddcropped = np.zeros((256, 256), dtype=np.float32)
        dmtcropped = np.zeros((256, 256), dtype=np.float32)
        acc = cpuacc(self.data, self.td)
        cpucalcdd(ddcropped, self.data, self.starts(self.shifts), self.td, self.fd, acc)
        cpucalcdmt(dmtcropped, self.data, self.starts(self.allshifts), self.td, acc)

        self.candy.dedispersed = Dedispersed(
            nt=256,
            nf=256,
            dm=self.dm,
            fh=self.fh,
            fl=self.fl,
            dt=self.dt * self.td,
            data=znorm(ddcropped),
            df=(self.fh - self.fl) / 256,
        )

        self.candy.dmtransform = DMTransform(
            nt=256,
            dm=self.dm,
            ddm=self.ddm,
            ndms=self.ndms,
            lodm=self.lodm,
            hidm=self.hidm,
            dt=self.dt * self.td,
            data=znorm(dmtcropped),
        )

        if not self.store:
            self.candy.sliced = None

        return self.candy


@dataclass
class GPUFeaturizer(Featurizer):
    def run(self) -> Candy:
        gpuselect(self.gpuid)
        stream = cuda.stream()

        data = gpudata(self.data)
        zero = gpuzeroof(data)
        datadevice = cuda.to_device(data, stream=stream)
        startsdevice = cuda.to_device(self.starts(self.shifts), stream=stream)
        allstartsdevice = cuda.to_device(self.starts(self.allshifts), stream=stream)
        ddcropped = cuda.device_array((256, 256), dtype=np.float32, stream=stream)  # type: ignore
        dmtcropped = cuda.device_array((256, 256), dtype=np.float32, stream=stream)  # type: ignore

        threads = (32, 8)
        blocks = (256 // threads[0], 256 // threads[1])
        gpucalcdd[blocks, threads, stream](  # type: ignore
            ddcropped,
            datadevice,
            startsdevice,
            self.td,
            self.fd,
            zero,
        )
        gpucalcdmt[blocks, threads, stream](  # type: ignore
            dmtcropped,
            datadevice,
            allstartsdevice,
            self.td,
            zero,
        )
        dd = ddcropped.copy_to_host(stream=stream)  # type: ignore
        dmt = dmtcropped.copy_to_host(stream=stream)  # type: ignore
        stream.synchronize()

        self.candy.dedispersed = Dedispersed(
            nt=256,
            nf=256,
            dm=self.dm,
            fh=self.fh,
            fl=self.fl,
            dt=self.dt * self.td,
            df=(self.fh - self.fl) / 256,
            data=znorm(dd),
        )

        self.candy.dmtransform = DMTransform(
            nt=256,
            dm=self.dm,
            ddm=self.ddm,
            ndms=self.ndms,
            lodm=self.lodm,
            hidm=self.hidm,
            dt=self.dt * self.td,
            data=znorm(dmt),
        )

        if not self.store:
            self.candy.sliced = None

        return self.candy


def featurize(
    candies: Candies,
    interface: Interface,
    njobs: int = 1,
    gpuid: int = -1,
    zoom: bool = True,
    store: bool = False,
    snratio: float = 0.1,
) -> Candies:
    return Candies(
        items=cast(
            list[Candy],
            [
                candy
                for candy in Parallel(n_jobs=njobs)(
                    delayed(_)()
                    for _ in [
                        Featurizer["CPU" if gpuid < 0 else "GPU"](
                            candy=candy,
                            zoom=zoom,
                            gpuid=gpuid,
                            store=store,
                            snratio=snratio,
                            interface=interface,
                        )
                        for candy in candies
                    ]
                )
                if candy is not None
            ],
        )
    )


__all__ = [
    "CPUFeaturizer",
    "Featurizer",
    "GPUFeaturizer",
    "featurize",
]
