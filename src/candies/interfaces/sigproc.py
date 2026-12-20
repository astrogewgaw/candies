import mmap
from dataclasses import dataclass
from pathlib import Path

import astropy.units as uzi
import numpy as np
from priwo import readhdr
from typing_extensions import Self

from candies.base import Candy, Slice
from candies.interfaces.base import FileInterface, padded


@dataclass
class SIGPROCFile(FileInterface):
    nskip: int

    @classmethod
    def load(cls, fn: str | Path) -> Self:
        fn = Path(fn)
        hdr = readhdr(fn)
        fh = hdr["fch1"]
        df = hdr["foff"]
        dt = hdr["tsamp"]
        nf = hdr["nchans"]
        nskip = hdr["size"]
        nbits = hdr["nbits"]
        nt = int(fn.stat().st_size - nskip) // nf // (nbits // 8)

        if df < 0:
            df = abs(df)
            bw = nf * df
            fl = fh - bw + (0.5 * df)
        else:
            fl = fh
            bw = nf * df
            fh = fl + bw - (0.5 * df)

        hdr["datafile"] = str(fn)

        if (src := hdr.get("source_name", None)) is not None:
            hdr["source"] = src

        if (mjd := hdr.get("tstart", None)) is not None:
            hdr["mjd"] = mjd

        if (ra := hdr.get("src_raj", None)) is not None:
            hdr["ra"] = hdr["raj2000"] = (
                f"{(hh := int(ra // 10000)):02d}h"
                f"{(mm := int((ra - hh * 10000) // 100)):02d}m"
                f"{(ra - hh * 10000 - mm * 100):05.2f}s"
            )

        if (dec := hdr.get("src_dej", None)) is not None:
            hdr["dec"] = hdr["decj2000"] = (
                f"{'-' if dec < 0 else ''}"
                f"{(dd := int(abs(dec) // 10000)):02d}d"
                f"{(mm := int((abs(dec) - dd * 10000) // 100)):02d}m"
                f"{(abs(dec) - dd * 10000 - mm * 100):05.2f}s"
            )

        return cls(
            fn=fn,
            nf=nf,
            nt=nt,
            df=df,
            dt=dt,
            fh=fh,
            extras=hdr,
            nbits=nbits,
            nskip=nskip,
        )

    def slice(self, candy: Candy) -> Candy:
        dtype = {8: np.uint8, 16: np.uint16, 32: np.float32, 64: np.float64}[self.nbits]
        N0, NR = self.window(candy)

        # Slices are time-major blocks of the file, returned as (nf, nt) views
        # without copying: the featurizers gather only the windows they need
        # (see `candies.featurize.compact`). Padded slices are built
        # time-major too, with per-channel medians as the padding.
        with open(self.fn, mode="rb") as f:
            mm = mmap.mmap(
                length=0,
                fileno=f.fileno(),
                prot=mmap.PROT_READ,
                flags=mmap.MAP_PRIVATE,
            )

        def block(n0: int, n: int) -> np.ndarray:
            return np.frombuffer(
                mm,
                dtype=dtype,
                count=n * self.nf,
                offset=(n0 * self.nf * (self.nbits // 8)) + self.nskip,
            ).reshape(-1, self.nf)

        # CASE 1: the data we need is firmly within the file, so no padding.
        if (N0 >= 0) and (N0 + NR) <= self.nt:
            data = block(N0, NR).T
        # CASE 2: not enough data at the beginning (pad by -N0 samples)...
        elif N0 < 0:
            # CASE 2A: ...but enough at the end.
            if (N0 + NR) <= self.nt:
                data = padded(block(0, NR + N0), NR, -N0).T
            # CASE 2B: ...and not enough at the end either.
            else:
                data = padded(block(0, self.nt), NR, -N0).T
        # CASE 3: enough data at the beginning, but not at the end.
        else:
            data = padded(block(N0, self.nt - N0), NR, 0).T
        nf, nt = data.shape
        tbeg = N0 * self.dt
        tend = tbeg + (NR * self.dt)

        hdr = dict(self.extras)
        if (mjd := hdr.get("mjd", None)) is not None:
            hdr["begmjd"] = mjd + (tbeg * uzi.s).to("day").value  # type: ignore
            hdr["endmjd"] = mjd + (tend * uzi.s).to("day").value  # type: ignore
            hdr["mjd"] = mjd + (candy.t0 * uzi.s).to("day").value  # type: ignore

        sliced = Slice(
            nf=nf,
            nt=nt,
            tbeg=tbeg,
            tend=tend,
            extras=hdr,
            fh=self.fh,
            fl=self.fl,
            bw=self.bw,
            df=self.df,
            dt=self.dt,
            nbits=self.nbits,
            fn=Path(f"{candy.id}.h5"),
            data=data,
        )
        candy.sliced = sliced
        candy.extras["tbeg"] = sliced.tbeg
        candy.extras["tend"] = sliced.tend
        candy.extras = {**candy.extras, **sliced.extras}
        return candy


__all__ = ["SIGPROCFile"]
