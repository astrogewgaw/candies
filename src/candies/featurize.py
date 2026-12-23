import os
import threading
from abc import abstractmethod
from dataclasses import dataclass
from typing import cast

import numpy as np
from autoregistry import Registry
from joblib import Parallel, delayed, effective_n_jobs
from numba import cuda, njit, prange, set_num_threads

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


@njit(cache=True, boundscheck=False)
def finite(x: float) -> float:
    """
    As `np.nan_to_num` does for one value: NaN -> 0, +-inf -> +-max float64.
    """
    if np.isnan(x):
        return 0.0
    if np.isinf(x):
        return 1.7976931348623157e308 if x > 0 else -1.7976931348623157e308
    return x


@njit(cache=True, boundscheck=False, error_model="numpy", nogil=True)
def znorm2d(X: np.ndarray) -> np.ndarray:
    nr, nc = X.shape
    Y = np.empty((nr, nc), dtype=np.float64)
    # Remove each row's least-squares line, as `scipy.signal.detrend` does.
    tm = (nc - 1) / 2.0
    stt = 0.0
    for jj in range(nc):
        stt += (jj - tm) * (jj - tm)
    for ii in range(nr):
        ym = 0.0
        for jj in range(nc):
            ym += finite(X[ii, jj])
        ym /= nc
        sty = 0.0
        for jj in range(nc):
            sty += (jj - tm) * (finite(X[ii, jj]) - ym)
        b = sty / stt
        for jj in range(nc):
            Y[ii, jj] = finite(X[ii, jj]) - ym - b * (jj - tm)
    Y -= np.median(Y)
    mu = 0.0
    for ii in range(nr):
        for jj in range(nc):
            mu += Y[ii, jj]
    mu /= nr * nc
    var = 0.0
    for ii in range(nr):
        for jj in range(nc):
            var += (Y[ii, jj] - mu) * (Y[ii, jj] - mu)
    sd = np.sqrt(var / (nr * nc))
    Z = np.empty((nr, nc), dtype=np.float32)
    for ii in range(nr):
        for jj in range(nc):
            Z[ii, jj] = finite(Y[ii, jj] / sd)
    return Z


def znorm(X: np.ndarray) -> np.ndarray:
    """
    Detrend each row (along time), subtract the median, divide by the standard
    deviation; in float64, returning float32. This is compiled without
    fastmath and sums in a fixed order, so it gives the same result on every
    CPU (scipy's `detrend` goes through LAPACK, and numpy's reductions through
    SIMD code, both of which differ between CPUs).
    """
    X = np.asarray(X, dtype=np.float64)
    return znorm2d(np.ascontiguousarray(X.reshape(-1, X.shape[-1]))).reshape(X.shape)


@dataclass
class Featurizer(Registry, recursive=False, suffix="Featurizer"):
    candy: Candy
    gpuid: int = -1
    zoom: bool = True
    store: bool = False
    snratio: float = 0.1
    interface: Interface | None = None
    nthreads: int = 0

    def __post_init__(self) -> None:
        # Channels are averaged down to 256 in whole groups.
        if self.candy.sliced is not None:
            nf = self.candy.sliced.data.shape[0]
        elif self.interface is not None:
            nf = self.interface.nf
        else:
            return
        if (nf < 256) or (nf % 256 != 0):
            raise CandiesError(
                f"NUMBER OF CHANNELS ({nf}) IS NOT A MULTIPLE OF 256. ABORT."
            )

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
        if self.nthreads > 0:
            try:
                set_num_threads(self.nthreads)
            except ValueError:  # More than numba's NUMBA_NUM_THREADS: keep its default.
                pass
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


# The CPU kernels run in parallel over outputs that do not interact (rows of
# the dedispersed image, DMs, or fixed chunks of channels), each computed by one
# thread in the same order as before, so the results do not depend on the
# number of threads.


@njit(cache=True, fastmath=True, boundscheck=False, error_model="numpy", parallel=True)
def cpucalcdd(Y, X, starts, td, fd, acc):
    """
    Each output row iiy sums channels iiy * fd + [0, fd), in order. `acc` is a
    template for the per-row accumulators.
    """
    nf = min(X.shape[0], Y.shape[0] * fd)
    for iiy in prange((nf + fd - 1) // fd):
        a = np.zeros_like(acc)
        for ii in range(iiy * fd, min((iiy + 1) * fd, nf)):
            cpuaddrow(a, X, ii, starts[ii])
        cpufold(Y, iiy, a, td)


@njit(cache=True, fastmath=True, boundscheck=False, error_model="numpy", parallel=True)
def cpucalcdmtdirect(Y, X, starts, td, acc):
    """
    The DM transform without boxcar sums, for td = 1, where they would only
    copy each row. `starts` are wrapped, as for `cpucalcdd`; `acc` is a
    template for the per-DM accumulators.
    """
    nf = X.shape[0]
    for kk in prange(Y.shape[0]):
        a = np.zeros_like(acc)
        for ii in range(nf):
            cpuaddrow(a, X, ii, starts[kk, ii])
        cpufold(Y, kk, a, td)


# The DM transform uses boxcar sums: B[p] = sum(X[ii, (p + q) % nt]) over
# q in [0, td), for every position p that some DM's window touches. Output
# column `jjy` for a window starting at `s` is then B[s + jjy * td], so the
# per-pixel cost no longer grows with td. B is stored by phase,
# E[r, m] = B[(mlo + m) * td + r], so that the 256 values one DM needs,
# E[s % td, s // td - mlo + jjy], are contiguous and the adds vectorise.


@njit(cache=True, fastmath=True, boundscheck=False, error_model="numpy")
def cpuboxcar(E, X, ii, p0, td, nm, zero):
    """
    E[r, m] = sum(X[ii, (p0 + m * td + r + q) % nt] for q in [0, td)), for r in
    [0, td) and m in [0, nm), as one running sum. The sum is exact for integer
    data, and for median-padded data (multiples of 0.5) in float64.
    """
    nt = X.shape[1]
    a = p0 % nt
    b = a
    acc = zero
    for _ in range(td):
        acc += X[ii, b]
        b += 1
        if b == nt:
            b = 0
    for m in range(nm):
        for r in range(td):
            E[r, m] = acc
            acc += X[ii, b]
            acc -= X[ii, a]
            a += 1
            if a == nt:
                a = 0
            b += 1
            if b == nt:
                b = 0


# Channels per chunk of the boxcar DM transform. The chunks are fixed (not tied
# to the number of threads) and their partial sums are added in chunk order.
CPUCHUNK = 256


@njit(cache=True, fastmath=True, boundscheck=False, error_model="numpy", parallel=True)
def cpucalcdmt(Y, X, starts, td, E, Yacc):
    """
    Y[kk, jjy] = sum over channels ii of B_ii[starts[kk, ii] + jjy * td]. The
    starts here are not wrapped, so that a channel's windows span only the
    range of its shifts; B is periodic in nt, so the result is the same. Each
    chunk c of CPUCHUNK channels sums into Yacc[c] with its own boxcar buffer
    E[c]; for integer data every sum is exact, so the chunks change nothing.
    """
    nf = X.shape[0]
    ndms, nw = Y.shape
    zero = Yacc.dtype.type(0)
    for c in prange(Yacc.shape[0]):
        Ec = E[c]
        Yc = Yacc[c]
        Yc[:] = 0
        for ii in range(c * CPUCHUNK, min((c + 1) * CPUCHUNK, nf)):
            lo = starts[0, ii]
            hi = lo
            for kk in range(1, ndms):
                lo = min(lo, starts[kk, ii])
                hi = max(hi, starts[kk, ii])
            mlo = lo // td
            nm = hi // td - mlo + nw
            cpuboxcar(Ec, X, ii, mlo * td, td, nm, zero)
            for kk in range(ndms):
                s = starts[kk, ii]
                row = Ec[s % td, s // td - mlo : s // td - mlo + nw]
                yrow = Yc[kk]
                for jjy in range(nw):
                    yrow[jjy] += row[jjy]
    for kk in prange(ndms):
        for jjy in range(nw):
            tot = Yacc[0, kk, jjy]
            for c in range(1, Yacc.shape[0]):
                tot += Yacc[c, kk, jjy]
            Y[kk, jjy] = tot


def cpuacc(X: np.ndarray, td: int) -> np.ndarray:
    """
    Row accumulator for the dedispersion kernel. Sums of up to 4096 8-bit
    samples are exact in float32 (< 2**24), so the cheaper type is used for
    them. Anything else is accumulated in float64.
    """
    dtype = np.float32 if X.dtype.itemsize == 1 else np.float64
    return np.zeros(256 * td, dtype=dtype)


def cpudmtacc(X: np.ndarray, td: int) -> type:
    """
    Accumulator type for the DM transform. Integer data uses int32 (twice as
    many lanes as float64) when no sum over td samples and all channels can
    overflow it. Anything else is accumulated in float64.
    """
    if np.issubdtype(X.dtype, np.integer):
        info = np.iinfo(X.dtype)
        if max(-int(info.min), int(info.max)) * td * X.shape[0] < 2**31:
            return np.int32
    return np.float64


def cpuboxcarsize(starts: np.ndarray, td: int) -> int:
    """
    Largest number of phase columns `nm` that `cpucalcdmt` needs for a channel.
    """
    return int((starts.max(axis=0) // td - starts.min(axis=0) // td).max()) + 256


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
def gpucalcdmtdirect(Y, X, starts, td, zero):
    """
    The DM transform without boxcar sums, for small td: each thread reads td
    samples per channel. `starts` are wrapped.
    """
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


# Below this td, the direct GPU kernel beats building boxcar sums (measured on
# an RTX 3080 Ti and a TITAN V, with 4096 channels and ~22500 samples).
GPUBOXCARMINTD = 4


# The GPU DM transform uses the same phase-ordered boxcar sums as the CPU one,
# for a chunk of `nc` channels at a time: E[ic, r, m] = B_{i0 + ic}[m * td + r].
# Here the starts are wrapped, so m runs up to (nt - 1) // td + 256. One thread
# computes the column m of every phase with a running sum (writes coalesce
# across m). The DMT kernel then reads E[ic, s % td, s // td + jjy], which is
# contiguous across a warp, once per channel instead of td times.


@cuda.jit(cache=True, fastmath=True)
def gpuboxcar(E, X, i0, td, zero):
    nf = X.shape[0]
    nt = X.shape[1]
    m, ic = cuda.grid(2)  # type: ignore
    ii = i0 + ic
    if (ic < E.shape[0]) and (m < E.shape[2]) and (ii < nf):
        a = (m * td) % nt
        b = a
        acc = zero
        for _ in range(td):
            acc += X[ii, b]
            b += 1
            if b >= nt:
                b -= nt
        for r in range(td):
            E[ic, r, m] = acc
            acc += X[ii, b]
            acc -= X[ii, a]
            a += 1
            if a >= nt:
                a -= nt
            b += 1
            if b >= nt:
                b -= nt


@cuda.jit(cache=True, fastmath=True)
def gpucalcdmt(Y, E, starts, i0, nf, td):
    jjy, kk = cuda.grid(2)  # type: ignore
    if (kk < Y.shape[0]) and (jjy < Y.shape[1]):
        acc = Y[kk, jjy]
        for ic in range(min(E.shape[0], nf - i0)):
            s = starts[kk, i0 + ic]
            acc += E[ic, s % td, s // td + jjy]
        Y[kk, jjy] = acc


@cuda.jit(cache=True)
def gpustarts(starts, dms, perdmshifts, j0, lo, ntc):
    """
    starts[kk, ii] = (j0 + int32(dms[kk] * perdmshifts[ii]) - lo[ii]) % ntc:
    the window starts of `Featurizer.starts(Featurizer.allshifts)`, relative to
    each channel's gathered window (see `layout`). A single float64 multiply,
    truncated, rounds the same on the GPU as on any CPU, and the kernel is
    compiled without fastmath so that nothing else changes it.
    """
    ii, kk = cuda.grid(2)  # type: ignore
    if (kk < starts.shape[0]) and (ii < starts.shape[1]):
        starts[kk, ii] = (j0 + np.int32(dms[kk] * perdmshifts[ii]) - lo[ii]) % ntc


# Both featurizers read only part of each channel. With zoom, the windows that
# the kernels read in channel ii lie within [lo[ii], lo[ii] + ntc), where lo is
# the start at the lowest trial DM and ntc spans the shift range plus 256 * td
# samples: often a small fraction of the slice. `compact` gathers these windows
# (wrapping, as the kernels would) into an (nf, ntc) array, and the starts are
# taken relative to lo, so the kernels sum the same samples. Slices are usually
# time-major blocks viewed as (nf, nt), so this gather is also the transpose.


def layout(f: "Featurizer") -> tuple[np.ndarray, int]:
    """
    Per-channel window offsets `lo` and width `ntc` of the gathered windows.
    When the windows would not be shorter than the slice, the whole slice is
    gathered (lo = 0, ntc = nt). Shifts grow with DM, so the extremes are those
    of the first and last trial DMs, computed exactly as `allshifts` does.
    """
    p = f.perdmshifts
    lo = np.int64(f.j0) + (f.dms[0] * p).astype(np.int32)
    hi = np.int64(f.j0) + (f.dms[-1] * p).astype(np.int32)
    ntc = int((hi - lo).max()) + 256 * f.td
    if ntc >= f.nt:
        return np.zeros(f.nf, dtype=np.int64), f.nt
    return lo, ntc


@njit(cache=True, boundscheck=False, nogil=True)
def compactblock(out, T, lo, b):
    """
    The rows of `compactrows` for channels 64 * b + [0, 64): T's rows are read
    in order across the union of the block's windows. Each row's 64 samples are
    one cache line, and the writes go to 64 sequential streams, so both sides
    stay in cache and TLB.
    """
    nt, nf = T.shape
    ntc = out.shape[1]
    i0 = b * 64
    i1 = min(i0 + 64, nf)
    vlo = lo[i0]
    vhi = lo[i0]
    for ii in range(i0 + 1, i1):
        vlo = min(vlo, lo[ii])
        vhi = max(vhi, lo[ii])
    r = vlo % nt
    for v in range(vlo, vhi + ntc):
        for ii in range(i0, i1):
            w = v - lo[ii]
            if (w >= 0) and (w < ntc):
                out[ii, w] = T[r, ii]
        r += 1
        if r == nt:
            r = 0


@njit(cache=True, boundscheck=False, nogil=True)
def compactchannel(out, X, lo, ii):
    """
    Channel ii of `compactchannels`: one or two contiguous runs.
    """
    nt = X.shape[1]
    ntc = out.shape[1]
    j = lo[ii] % nt
    n1 = min(ntc, nt - j)
    out[ii, :n1] = X[ii, j : j + n1]
    out[ii, n1:] = X[ii, : ntc - n1]


@njit(cache=True, boundscheck=False, parallel=True)
def compactrows(out, T, lo):
    """
    out[ii, w] = T[(lo[ii] + w) % nt, ii], for a time-major (nt, nf) T, on
    numba's threads, one block of 64 channels at a time.
    """
    for b in prange((T.shape[1] + 63) // 64):
        compactblock(out, T, lo, b)


@njit(cache=True, boundscheck=False, nogil=True)
def compactrowsserial(out, T, lo):
    """
    `compactrows` on the calling thread, without the GIL.
    """
    for b in range((T.shape[1] + 63) // 64):
        compactblock(out, T, lo, b)


@njit(cache=True, boundscheck=False, parallel=True)
def compactchannels(out, X, lo):
    """
    out[ii, w] = X[ii, (lo[ii] + w) % nt], for a channel-major (nf, nt) X, on
    numba's threads.
    """
    for ii in prange(X.shape[0]):
        compactchannel(out, X, lo, ii)


@njit(cache=True, boundscheck=False, nogil=True)
def compactchannelsserial(out, X, lo):
    """
    `compactchannels` on the calling thread, without the GIL.
    """
    for ii in range(X.shape[0]):
        compactchannel(out, X, lo, ii)


def compact(
    out: np.ndarray, X: np.ndarray, lo: np.ndarray, parallel: bool = True
) -> None:
    """
    out[ii, w] = X[ii, (lo[ii] + w) % nt], for w in [0, ntc) and ntc <= nt,
    reading X in its own memory order: row by row for a time-major slice
    viewed as (nf, nt) (what the interfaces return), channel by channel
    otherwise. With parallel=False it runs on the calling thread only, without
    the GIL, for callers that are threads themselves: numba's default thread
    pool cannot be entered from several threads at once.
    """
    if X.strides[0] < X.strides[1]:
        (compactrows if parallel else compactrowsserial)(out, X.T, lo)
    else:
        (compactchannels if parallel else compactchannelsserial)(out, X, lo)


# The GPU's state is kept per thread: featurize() runs GPU jobs as threads that
# share one CUDA context, each with its own stream and pinned buffer.
_gpustate = threading.local()


def gpupinned(shape: tuple[int, int], dtype: np.dtype) -> np.ndarray:
    """
    A page-locked host buffer for this thread, reused across candidates (each
    run synchronises before returning) and grown as needed, so copies to the
    GPU run at full speed without a pinned allocation per candidate.
    """
    pinned = _gpustate.pinned
    n = shape[0] * shape[1]
    buf = pinned.get(dtype)
    if (buf is None) or (buf.size < n):
        size = max(n, int(1.5 * buf.size)) if buf is not None else n
        buf = cuda.pinned_array(size, dtype=dtype)  # type: ignore
        pinned[dtype] = buf
    return buf[:n].reshape(shape)


def gpuzeroof(X: np.ndarray) -> np.float32 | np.float64:
    return np.float32(0) if X.dtype.itemsize == 1 else np.float64(0)


def gpudtype(X: np.ndarray) -> np.dtype:
    """
    Type of the data copied to the GPU: integer samples keep their (small)
    dtype, anything else (e.g. median-padded float64 slices) is sent as float32.
    """
    if np.issubdtype(X.dtype, np.integer):
        return X.dtype
    return np.dtype(np.float32)


def gpuselect(gpuid: int) -> None:
    """
    Select a GPU once per thread and keep its context alive, instead of
    creating and destroying a context for every candidate.
    """
    current = getattr(_gpustate, "gpuid", None)
    if current != gpuid:
        if current is not None:
            _gpustate.pinned.clear()
            cuda.close()
        cuda.select_device(gpuid)
        _gpustate.gpuid = gpuid
        _gpustate.pinned = {}


@dataclass
class CPUFeaturizer(Featurizer):
    def run(self) -> Candy:
        ddcropped = np.zeros((256, 256), dtype=np.float32)
        dmtcropped = np.zeros((256, 256), dtype=np.float32)

        lo, ntc = layout(self)
        if (ntc == self.nt) and self.data.flags.c_contiguous:
            data = self.data
        else:
            data = np.empty((self.nf, ntc), dtype=self.data.dtype)
            compact(data, self.data, lo)

        j0 = np.int64(self.j0)
        acc = cpuacc(data, self.td)
        starts = ((j0 + self.shifts - lo) % ntc).astype(np.int32)
        cpucalcdd(ddcropped, data, starts, self.td, self.fd, acc)

        if self.td == 1:
            allstarts = ((j0 + self.allshifts - lo) % ntc).astype(np.int32)
            cpucalcdmtdirect(dmtcropped, data, allstarts, self.td, acc)
        else:
            # Not wrapped: the boxcar sums are periodic in ntc anyway, and a
            # channel's windows then span only the range of its shifts.
            dtype = cpudmtacc(data, self.td)
            allstarts = j0 + self.allshifts - lo
            nchunks = -(-self.nf // CPUCHUNK)
            nm = cpuboxcarsize(allstarts, self.td)
            E = np.empty((nchunks, self.td, nm), dtype=dtype)
            Yacc = np.empty((nchunks, 256, 256), dtype=dtype)
            cpucalcdmt(dmtcropped, data, allstarts, self.td, E, Yacc)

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

        lo, ntc = layout(self)
        data = gpupinned((self.nf, ntc), gpudtype(self.data))
        compact(data, self.data, lo, parallel=self.nthreads != 1)
        zero = gpuzeroof(data)
        datadevice = cuda.to_device(data, stream=stream)
        starts = (np.int64(self.j0) + self.shifts - lo) % ntc
        startsdevice = cuda.to_device(starts.astype(np.int32), stream=stream)
        lodevice = cuda.to_device(lo, stream=stream)
        dmsdevice = cuda.to_device(self.dms, stream=stream)
        perdmshiftsdevice = cuda.to_device(self.perdmshifts, stream=stream)
        allstartsdevice = cuda.device_array(
            (self.ndms, self.nf),
            dtype=np.int32,  # type: ignore
            stream=stream,
        )
        gpustarts[(-(-self.nf // 128), self.ndms), (128, 1), stream](  # type: ignore
            allstartsdevice,
            dmsdevice,
            perdmshiftsdevice,
            self.j0,
            lodevice,
            ntc,
        )
        ddcropped = cuda.device_array((256, 256), dtype=np.float32, stream=stream)  # type: ignore
        dmtcropped = cuda.to_device(
            np.zeros((256, 256), dtype=zero.dtype), stream=stream
        )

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
        if self.td < GPUBOXCARMINTD:
            gpucalcdmtdirect[blocks, threads, stream](  # type: ignore
                dmtcropped,
                datadevice,
                allstartsdevice,
                self.td,
                zero,
            )
        else:
            # Boxcar sums for `nc` channels at a time, in at most ~2**24 elements.
            nm = (ntc - 1) // self.td + 256
            nc = max(1, min(self.nf, 2**24 // (self.td * nm)))
            boxcars = cuda.device_array(
                (nc, self.td, nm),
                dtype=zero.dtype,  # type: ignore
                stream=stream,
            )
            bcthreads = (32, 8)
            bcblocks = (-(-nm // bcthreads[0]), -(-nc // bcthreads[1]))
            for i0 in range(0, self.nf, nc):
                gpuboxcar[bcblocks, bcthreads, stream](  # type: ignore
                    boxcars,
                    datadevice,
                    i0,
                    self.td,
                    zero,
                )
                gpucalcdmt[blocks, threads, stream](  # type: ignore
                    dmtcropped,
                    boxcars,
                    allstartsdevice,
                    i0,
                    self.nf,
                    self.td,
                )
        dd = ddcropped.copy_to_host(stream=stream)  # type: ignore
        dmt = dmtcropped.copy_to_host(stream=stream)  # type: ignore
        stream.synchronize()
        dmt = dmt.astype(np.float32)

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
    """
    Featurize candidates, `njobs` at a time (with joblib). CPU jobs are
    processes, and each one's kernels use its share of the cores, so the two
    levels of parallelism do not oversubscribe them. GPU jobs are threads that
    share one CUDA context, so that one job's host work (slicing and gathering,
    without the GIL) overlaps another's copies and kernels.
    """
    njobs = effective_n_jobs(njobs)
    if gpuid >= 0:
        prefer, nthreads = "threads", (1 if njobs > 1 else 0)
    else:
        prefer, nthreads = "processes", max(1, (os.cpu_count() or 1) // njobs)
    return Candies(
        items=cast(
            list[Candy],
            [
                candy
                for candy in Parallel(n_jobs=njobs, prefer=prefer)(
                    delayed(_)()
                    for _ in [
                        Featurizer["CPU" if gpuid < 0 else "GPU"](
                            candy=candy,
                            zoom=zoom,
                            gpuid=gpuid,
                            store=store,
                            snratio=snratio,
                            interface=interface,
                            nthreads=nthreads,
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
