import mmap
import re
from dataclasses import dataclass
from pathlib import Path

import astropy.units as uzi
import numpy as np
from typing_extensions import Self

from candies.base import Candy, Slice
from candies.interfaces.base import FileInterface, padded


@dataclass
class GMRTFile(FileInterface):
    @classmethod
    def load(cls, fn: str | Path) -> Self:
        hdr = {}
        fn = Path(fn)
        with open(fn.with_suffix(".hdr"), "r") as f:
            for line in (line.strip() for line in f):
                if line.startswith("#"):
                    continue
                key, val = re.split(r"\s+:\s+", line)
                key = key.strip()
                val = val.strip()
                try:
                    name, conv = {
                        "Site": ("site", str),
                        "Observer": ("observer", str),
                        "Proposal": ("proposal", str),
                        "Array Mode": ("beammode", str),
                        "Observing Mode": ("obsmode", str),
                        "Date": ("istdate", str),
                        "Num Antennas": ("nant", int),
                        "Antenna List": ("antlist", str),
                        "Num Channels": ("nf", int),
                        "Channel width": ("df", float),
                        "Frequency Ch.1": ("f0", float),
                        "Num bits/sample": ("nbits", int),
                        "MJD": ("mjdi", float),
                        "UTC": ("isttime", str),
                        "Source": ("source", str),
                        "Coordinates": ("coords", str),
                        "Obs. Length": ("obslen", int),
                        "Bad Channels": ("badchans", str),
                        "Bit shift value": ("bitshift", int),
                        "Sampling Time": ("dt", lambda x: float(x) * 1e-6),
                        "Polarizations": ("npol", lambda x: 1 if x == "Total I" else 4),
                        "Drift Rate": (
                            "driftrates",
                            lambda x: [float(_.strip()) for _ in x.split(",")],
                        ),
                    }[key]
                    hdr[name] = conv(val)
                except KeyError:
                    pass

        hdr["istdatetime"] = " ".join([hdr["istdate"], hdr["isttime"][:-3]])

        ra, dec = hdr["coords"].split(",")
        rah, ram, ras = ra.strip().split(":")
        decd, decm, decs = dec.strip().split(":")
        ra = hdr["ra"] = hdr["raj2000"] = f"{rah}h{ram}m{ras}s"
        dec = hdr["dec"] = hdr["decj2000"] = f"{decd}d{decm}m{decs}s"
        hdr["coords"] = f"{ra} {dec}"

        if hdr["df"] < 0:
            hdr["ascending"] = False
            hdr["fh"] = hdr["f0"]
            hdr["df"] = abs(hdr["df"])
            hdr["bw"] = hdr["nf"] * hdr["df"]
            hdr["fl"] = hdr["fh"] - hdr["bw"] + (0.5 * hdr["df"])
        else:
            hdr["ascending"] = True
            hdr["bw"] = hdr["nf"] * hdr["df"]
            hdr["fh"] = hdr["f0"] + (hdr["nf"] - 1) * hdr["df"]
            hdr["fl"] = hdr["fh"] - hdr["bw"] + (0.5 * hdr["df"])

        hdr["nt"] = fn.stat().st_size // hdr["nf"] // (hdr["nbits"] // 8)
        hdr["datafile"] = str(fn)
        return cls(
            fn=fn,
            extras=hdr,
            nf=hdr["nf"],
            nt=hdr["nt"],
            df=hdr["df"],
            dt=hdr["dt"],
            fh=hdr["fh"],
            nbits=hdr["nbits"],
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
            data = np.frombuffer(
                mm,
                dtype=dtype,
                count=n * self.nf,
                offset=(n0 * self.nf) * (self.nbits // 8),
            ).reshape(-1, self.nf)
            # Raw GMRT files can start at the lowest frequency, but channel 0 of
            # a slice is always the highest one.
            return data[:, ::-1] if self.extras["ascending"] else data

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


__all__ = ["GMRTFile"]
