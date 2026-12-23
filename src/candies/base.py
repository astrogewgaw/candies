import re
from collections.abc import MutableSequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, cast

import h5py as h5
import numpy as np
import pandas as pd
import pytz
from astropy.time import Time
from priwo import readfil, readhdr, writefil
from rich.console import Console
from rich.table import Table
from typing_extensions import Self

if TYPE_CHECKING:
    from ultraplot.axes import Axes

# HDF5 compression for features and stored slices. Level 4 is within a few per
# cent of level 9 in size and, for stored slices, about 30x faster; the shuffle
# filter makes float32 features about 7% smaller. Both filters are built into
# HDF5, so every reader (FETCH included) can decode them.
COMPRESSION = {"compression": "gzip", "compression_opts": 4, "shuffle": True}


def h5open(fn: "str | Path | h5.File", mode: str) -> AbstractContextManager[h5.File]:
    """
    Open `fn` as an HDF5 file, or, if it is one already open, hand it back
    without closing it afterwards.
    """
    return nullcontext(fn) if isinstance(fn, h5.File) else h5.File(fn, mode)


class CandiesError(Exception):
    pass


def checkfoff(foff: float, fn: str | Path) -> None:
    """
    Refuse filterbank files whose channels are not in descending order of
    frequency. The header can describe them (`foff > 0`), but the convention is
    that `fch1` is the highest frequency: SIGPROC's `dedisperse` refuses such
    files as well, and PRESTO assumes that they do not occur.
    """
    if foff >= 0:
        raise CandiesError(
            f"CHANNELS IN {fn} ARE NOT IN DESCENDING ORDER (FOFF = {foff}). ABORT."
        )


def sigprocangle(angle: str | float, perradian: float) -> float:
    """
    An angle as SIGPROC headers store it: `hhmmss.s` or `ddmmss.s`, as a float.
    Takes strings such as `03h32m59.4s` or `-10d05m03.2s`, or radians, with
    `perradian` the number of hours or degrees in a radian.
    """
    if isinstance(angle, str):
        negative = angle.strip().startswith("-")
        x, m, s = (abs(float(_)) for _ in re.split(r"[hdms]", angle)[:3])
    else:
        negative = angle < 0
        # Rounded first, so that the seconds never come out as 60.
        m, s = divmod(round(abs(float(angle)) * perradian * 3600, 4), 60)
        x, m = divmod(m, 60)
    value = x * 1e4 + m * 1e2 + s
    return -value if negative else value


@dataclass
class Dedispersed:
    nt: int
    nf: int
    df: float
    dt: float
    fl: float
    fh: float
    dm: float
    data: np.ndarray

    @classmethod
    def load(cls, fn: str | Path):
        with h5.File(fn, "r") as f:
            attrs = dict(f.attrs.items())
            return cls(
                nt=int(attrs["nt"]),
                nf=int(attrs["nf"]),
                df=float(attrs["df"]),
                dt=float(attrs["dt"]),
                fl=float(attrs["fl"]),
                fh=float(attrs["fh"]),
                dm=float(attrs["dm"]),
                data=np.asarray(f["data_freq_time"]).T,
            )

    @property
    def freqs(self) -> np.ndarray:
        return np.linspace(self.fh, self.fl, self.nf)

    @property
    def times(self) -> np.ndarray:
        ntmid = self.nt // 2
        deltat = ntmid * self.dt * 1e3
        return np.linspace(-deltat, +deltat, self.nt)

    @property
    def profile(self) -> np.ndarray:
        return self.data.sum(0)

    def save(self, fn: "str | Path | h5.File") -> None:
        with h5open(fn, "a") as f:
            f.attrs["nf"] = self.nf
            f.attrs["nt"] = self.nt
            f.attrs["dt"] = self.dt
            f.attrs["df"] = self.df
            f.attrs["fl"] = self.fl
            f.attrs["fh"] = self.fh
            f.attrs["dm"] = self.dm
            dataset = f.create_dataset(
                "data_freq_time",
                data=self.data.T,
                **COMPRESSION,
            )
            dataset.dims[1].label = b"time"
            dataset.dims[0].label = b"frequency"

    def plot(
        self,
        ax: "Axes | None" = None,
        show: bool = True,
        showprofile: bool = True,
        save: str | Path | bool = False,
        **kwargs,
    ):
        import ultraplot as uplt  # Plotting libraries load slowly: import them only here.

        def plotter(ax):
            hm = ax.imshow(
                self.data,
                cmap="batloww",
                aspect="auto",
                interpolation="none",
                vmin=self.data.min(),
                vmax=self.data.max(),
                extent=(self.times[0], self.times[-1], self.freqs[-1], self.freqs[0]),
            )
            ax.colorbar(hm)
            ax.format(ylabel=r"$\nu$ (MHz)", xlabel=r"$\Delta t$ (ms)")

            if showprofile:
                px = ax.panel("t", width="5em")
                px.plot(self.times, self.profile, color="black")
                px.format(yticklabels=[], xlabel=r"$\Delta t$ (ms)")

        if ax is None:
            fig = uplt.figure(width=3.5, height=3.5, dpi=kwargs.get("dpi", 150))
            ax = cast("Axes", fig.subplot())
            plotter(ax)
            if show:
                uplt.show()
            if save:
                if not isinstance(save, str | Path):
                    save = "dedispersed.png"
                fig.savefig(save, dpi=kwargs.get("dpi", 150))
        else:
            plotter(ax)


@dataclass
class DMTransform:
    nt: int
    ndms: int
    dm: float
    dt: float
    ddm: float
    lodm: float
    hidm: float
    data: np.ndarray

    @classmethod
    def load(cls, fn: str | Path):
        with h5.File(fn, "r") as f:
            attrs = dict(f.attrs.items())
            return cls(
                nt=int(attrs["nt"]),
                dm=float(attrs["dm"]),
                dt=float(attrs["dt"]),
                ddm=float(attrs["ddm"]),
                ndms=int(attrs["ndms"]),
                lodm=float(attrs["lodm"]),
                hidm=float(attrs["hidm"]),
                data=np.asarray(f["data_dm_time"]),
            )

    @property
    def dms(self) -> np.ndarray:
        return np.linspace(self.lodm, self.hidm, self.ndms)

    @property
    def times(self) -> np.ndarray:
        ntmid = self.nt // 2
        deltat = ntmid * self.dt * 1e3
        return np.linspace(-deltat, +deltat, self.nt)

    def save(self, fn: "str | Path | h5.File") -> None:
        with h5open(fn, "a") as f:
            f.attrs["nt"] = self.nt
            f.attrs["dt"] = self.dt
            f.attrs["dm"] = self.dm
            f.attrs["ddm"] = self.ddm
            f.attrs["ndms"] = self.ndms
            f.attrs["lodm"] = self.lodm
            f.attrs["hidm"] = self.hidm
            dmtset = f.create_dataset(
                "data_dm_time",
                data=self.data,
                **COMPRESSION,
            )
            dmtset.dims[0].label = b"dm"
            dmtset.dims[1].label = b"time"

    def plot(
        self,
        ax: "Axes | None" = None,
        show: bool = True,
        save: str | Path | bool = False,
        **kwargs,
    ):
        import ultraplot as uplt  # Plotting libraries load slowly: import them only here.

        def plotter(ax):
            hm = ax.imshow(
                self.data,
                cmap="batloww",
                aspect="auto",
                interpolation="none",
                vmin=self.data.min(),
                vmax=self.data.max(),
                extent=(self.times[0], self.times[-1], self.dms[-1], self.dms[0]),
            )
            ax.colorbar(hm)
            ax.format(ylabel=r"DM (pc cm$^{-3}$)", xlabel=r"$\Delta t$ (ms)")

        if ax is None:
            fig = uplt.figure(width=3.5, height=3.5, dpi=kwargs.get("dpi", 150))
            ax = cast("Axes", fig.subplot())
            plotter(ax)
            if show:
                uplt.show()
            if save:
                if not isinstance(save, str | Path):
                    save = "dmtransform.png"
                fig.savefig(save, dpi=kwargs.get("dpi", 150))
        else:
            plotter(ax)


@dataclass
class Slice:
    data: np.ndarray
    fn: Path

    nf: int
    nt: int
    df: float
    dt: float
    fh: float
    fl: float
    bw: float
    nbits: int
    tbeg: float
    tend: float
    extras: dict = field(default_factory=dict)

    @classmethod
    def load(cls, fn: str | Path) -> Self:
        fn = Path(fn)
        match fn.suffix:
            case ".h5":
                with h5.File(fn, "r") as f:
                    extras = dict(f.attrs.items())
                    data = np.asarray(f["data"])
                    return cls(
                        fn=fn,
                        data=data,
                        extras=extras,
                        nf=int(extras["nf"]),
                        nt=int(extras["nt"]),
                        df=float(extras["df"]),
                        dt=float(extras["dt"]),
                        fh=float(extras["fh"]),
                        fl=float(extras["fl"]),
                        bw=float(extras["bw"]),
                        nbits=int(extras["nbits"]),
                        tbeg=float(extras["tbeg"]),
                        tend=float(extras["tend"]),
                    )
            case ".fil":
                meta, data = readfil(fn)
                nf, nt = data.shape

                fh = meta["fch1"]
                df = meta["foff"]
                dt = meta["tsamp"]
                nbits = meta["nbits"]

                checkfoff(df, fn)
                df = abs(df)
                bw = nf * df
                fl = fh - bw + (0.5 * df)

                return cls(
                    fn=fn,
                    nf=nf,
                    nt=nt,
                    fh=fh,
                    dt=dt,
                    df=df,
                    fl=fl,
                    bw=bw,
                    tbeg=0.0,
                    data=data,
                    extras=meta,
                    nbits=nbits,
                    tend=nt * dt,
                )
            case _:
                raise CandiesError("INVALID DATA FORMAT. ABORT.")

    @property
    def freqs(self) -> np.ndarray:
        return np.linspace(self.fh, self.fl, self.nf)

    @property
    def times(self) -> np.ndarray:
        ntmid = self.nt // 2
        deltat = ntmid * self.dt * 1e3
        return np.linspace(-deltat, +deltat, self.nt)

    @property
    def profile(self) -> np.ndarray:
        return self.data.sum(0)

    def store(self, fn: str | Path | None = None) -> None:
        fn = Path(fn if fn is not None else self.fn)
        match fn.suffix:
            case ".h5":
                with h5.File(fn, "w") as f:
                    f.attrs["nf"] = self.nf
                    f.attrs["nt"] = self.nt
                    f.attrs["df"] = self.df
                    f.attrs["dt"] = self.dt
                    f.attrs["fh"] = self.fh
                    f.attrs["fl"] = self.fl
                    f.attrs["bw"] = self.bw
                    f.attrs["tbeg"] = self.tbeg
                    f.attrs["tend"] = self.tend
                    f.attrs["nbits"] = self.nbits
                    for key, value in self.extras.items():
                        f.attrs[key] = value
                    dataset = f.create_dataset(
                        "data",
                        data=self.data,
                        dtype=self.data.dtype,
                        **COMPRESSION,
                    )
                    dataset.dims[1].label = b"time"
                    dataset.dims[0].label = b"frequency"
            case ".fil":
                # The samples may be wider than `nbits` says (padded slices are
                # floats), so the header follows the data. SIGPROC has no 64-bit
                # floats, so those are written as 32-bit ones.
                data = self.data
                if data.dtype == np.float64:
                    data = data.astype(np.float32)
                hdr = {
                    "size": 0,  # Not written, but `writefil` needs the key.
                    "nifs": 1,
                    "data_type": 1,
                    "fch1": self.fh,
                    "foff": -self.df,
                    "tsamp": self.dt,
                    "nchans": self.nf,
                    "nbits": data.dtype.itemsize * 8,
                    "rawdatafile": str(fn),
                    "tstart": self.extras.get("begmjd", self.extras.get("mjd", 0.0)),
                    "src_raj": 0.0,
                    "src_dej": 0.0,
                    "machine_id": self.extras.get("machine_id", 0),
                    "barycentric": self.extras.get("barycentric", 0),
                    "telescope_id": self.extras.get("telescope_id", 0),
                    "pulsarcentric": self.extras.get("pulsarcentric", 0),
                    "source_name": self.extras.get("source_name", "UNKNOWN"),
                }
                for key, names, perradian in [
                    ("src_raj", ("raj2000", "ra"), 12 / np.pi),
                    ("src_dej", ("decj2000", "dec"), 180 / np.pi),
                ]:
                    if key in self.extras:
                        hdr[key] = float(self.extras[key])
                        continue
                    for name in names:
                        if name in self.extras:
                            hdr[key] = sigprocangle(self.extras[name], perradian)
                            break
                writefil(hdr, data, fn)
            case _:
                raise CandiesError("INVALID DATA FORMAT. ABORT.")

    def plot(
        self,
        ax: "Axes | None" = None,
        show: bool = True,
        save: str | Path | bool = False,
        **kwargs,
    ):
        import ultraplot as uplt  # Plotting libraries load slowly: import them only here.

        def plotter(ax):
            hm = ax.imshow(
                self.data,
                cmap="batloww",
                aspect="auto",
                vmin=self.data.min(),
                vmax=self.data.max(),
                extent=(self.times[0], self.times[-1], self.freqs[-1], self.freqs[0]),
            )
            ax.colorbar(hm)
            ax.format(ylabel=r"$\nu$ (MHz)", xlabel=r"$\Delta t$ (ms)")

        if ax is None:
            fig = uplt.figure(width=3.5, height=3.5, dpi=kwargs.get("dpi", 150))
            ax = cast("Axes", fig.subplot())
            plotter(ax)
            ax.format(suptitle=str(self.fn.name))
            if show:
                uplt.show()
            if save:
                if not isinstance(save, str | Path):
                    save = self.fn.with_suffix(".png")
                fig.savefig(save, dpi=kwargs.get("dpi", 150))
        else:
            plotter(ax)
            ax.format(title=str(self.fn.name))


@dataclass
class Candy:
    dm: float
    t0: float
    wbin: int
    snr: float

    beam: int = 0
    label: bool = False
    probability: float = 0.0
    sliced: Slice | None = None
    dedispersed: Dedispersed | None = None
    dmtransform: DMTransform | None = None
    extras: dict = field(default_factory=dict)

    @property
    def id(self) -> str:
        return "".join(
            [
                (
                    f"MJD{mjd:.7f}_"
                    if (
                        mjd := (
                            self.extras.get("mjd", None)
                            if self.extras is not None
                            else None
                        )
                    )
                    is not None
                    else ""
                ),
                f"T{self.t0:.7f}_",
                f"DM{self.dm:.5f}_",
                f"SNR{self.snr:.5f}",
            ]
        )

    def __str__(self) -> str:
        return self.id

    def __repr__(self) -> str:
        return self.__str__()

    @classmethod
    def load(cls, fn: str | Path) -> Self:
        fn = Path(fn)
        with h5.File(fn, "r") as f:
            attrs = dict(f.attrs.items())
            return cls(
                dm=float(attrs["dm"]),
                t0=float(attrs["t0"]),
                snr=float(attrs["snr"]),
                wbin=int(attrs["wbin"]),
                label=bool(attrs["label"]),
                beam=int(attrs.get("beam", 0)),
                dmtransform=DMTransform.load(fn=fn),
                dedispersed=Dedispersed.load(fn=fn),
                extras=dict(f["extras"].attrs.items()),
                probability=float(attrs["probability"]),
            )

    def save(self, fn: str | Path | None = None) -> None:
        if fn is not None:
            fn = Path(fn)
            if fn.is_dir():
                fn = fn / (self.id + ".h5")
        else:
            fn = Path.cwd() / (self.id + ".h5")
        with h5.File(fn, "w") as f:
            f.attrs["dm"] = self.dm
            f.attrs["t0"] = self.t0
            f.attrs["snr"] = self.snr
            f.attrs["wbin"] = self.wbin
            f.attrs["beam"] = self.beam
            f.attrs["label"] = self.label
            f.attrs["probability"] = self.probability
            group = f.create_group("extras")
            for key, value in self.extras.items():
                group.attrs[key] = value
            if self.dedispersed is not None:
                self.dedispersed.save(fn=f)
            if self.dmtransform is not None:
                self.dmtransform.save(fn=f)

    def plot(
        self,
        show: bool = True,
        showdd: bool = True,
        showdmt: bool = True,
        showtable: bool = True,
        showprofile: bool = True,
        save: str | Path | bool = False,
        **kwargs,
    ):
        import ultraplot as uplt  # Plotting libraries load slowly: import them only here.

        if (self.dedispersed is not None) and (self.dmtransform is not None):
            nrows, ncols = {
                (1, 1, 1): (2, 3),
                (1, 1, 0): (2, 2),
                (1, 0, 0): (1, 2),
                (0, 1, 0): (1, 2),
                (0, 0, 1): (1, 1),
                (1, 0, 1): (1, 3),
                (0, 1, 1): (1, 3),
            }[(showdd, showdmt, showtable)]
            gs = uplt.GridSpec(nrows=nrows, ncols=ncols)

            width, height = 2.5 * ncols, 3.0 * nrows
            if not (showdd or showdmt):
                # The row labels are drawn outside the table's axes: without
                # room for them, the layout shrinks the axes to nothing.
                width, height = 6.0, 6.0
            # Lay out and save at the same dpi, or matplotlib parses every
            # mathtext string twice (once per dpi), thrashing its small cache.
            fig = uplt.figure(
                width=width,
                height=height,
                share=False,
                dpi=kwargs.get("dpi", 150),
            )

            if showdd:
                axtop = fig.subplot(gs[0, 0:2])
                self.dedispersed.plot(ax=axtop, showprofile=showprofile)

            if showdmt:
                axbtm = fig.subplot(gs[1 if showdd else 0, 0:2])
                self.dmtransform.plot(ax=axbtm)

            if showtable:
                axtab = fig.subplot(gs[:, 2 if (showdd or showdmt) else 0])

                cells = {}
                cells["FRB or RFI?"] = [f"{'FRB' if self.label else 'RFI'}"]
                cells["Probability"] = [f"{self.probability:.4f}"]
                if len(hdr := self.extras) > 0:
                    src = str(hdr.get("source", "NA"))
                    ra = str(
                        next((hdr[_] for _ in ["raj2000", "ra"] if _ in hdr), "NA")
                    )
                    dec = str(
                        next((hdr[_] for _ in ["decj2000", "dec"] if _ in hdr), "NA")
                    )
                    cells["Source name"] = [src]
                    cells["Right ascension, RA (J2000)"] = [ra]
                    cells["Declination, DEC (J2000)"] = [dec]
                cells[r"$t_{cand}$"] = [f"{self.t0:.2f} s"]
                if len(hdr := self.extras) > 0:
                    mjd = hdr.get("mjd", "NA")
                    cells["MJD"] = [f"{mjd:.9f}" if isinstance(mjd, float) else mjd]
                cells["DM"] = [f"{self.dm:.2f} pc cm$^{{-3}}$"]
                cells["SNR"] = [f"{self.snr:.2f}"]
                cells[r"$W_{bin}$"] = [f"{self.wbin:d} bins"]
                cells[r"$N_{t}$ (original)"] = [
                    f"{self.dedispersed.nt * (1 if self.wbin < 3 else int(self.wbin / 2)):d}"
                ]
                cells[r"$N_{t}$ (downsampled)"] = [f"{self.dedispersed.nt:d}"]
                if len(hdr := self.extras) > 0:
                    nforig = next((hdr[_] for _ in ["nf", "nchans"] if _ in hdr), "NA")
                    cells[r"$N_{\nu}$ (original)"] = [
                        f"{nforig:d}" if isinstance(nforig, int) else nforig
                    ]
                cells[r"$N_{\nu}$ (downsampled)"] = [f"{self.dedispersed.nf:d}"]
                if len(hdr := self.extras) > 0:
                    dtorig = next((hdr[_] for _ in ["dt", "tsamp"] if _ in hdr), "NA")
                    cells[r"$\delta t$ (original)"] = [
                        (
                            rf"{dtorig * 1e6:.2f} $\mu$s"
                            if isinstance(dtorig, float)
                            else dtorig
                        )
                    ]
                cells[r"$\delta t$ (downsampled)"] = [
                    rf"{self.dedispersed.dt * 1e6:.2f} $\mu$s"
                ]
                if len(hdr := self.extras) > 0:
                    dforig = next(
                        (hdr[_] for _ in ["df", "foff", "chanwidth"] if _ in hdr),
                        "NA",
                    )
                    cells[r"$\delta \nu$ (original)"] = [
                        (
                            f"{dforig * 1e3:.2f} kHz"
                            if isinstance(dforig, float)
                            else dforig
                        )
                    ]
                cells[r"$\delta \nu$ (downsampled)"] = [
                    f"{self.dedispersed.df * 1e3:.2f} kHz"
                ]
                cells[r"$\nu_{first}$"] = [f"{self.dedispersed.fh:.2f} MHz"]
                cells[r"$\nu_{last}$"] = [f"{self.dedispersed.fl:.2f} MHz"]
                cells[r"$N_{DM}$"] = [f"{self.dmtransform.ndms:d}"]
                cells[r"$\delta$DM"] = [f"{self.dmtransform.ddm:.2f} pc cm$^{{-3}}$"]
                cells[r"$DM_{low}$"] = [f"{self.dmtransform.lodm:.2f} pc cm$^{{-3}}$"]
                cells[r"$DM_{high}$"] = [f"{self.dmtransform.hidm:.2f} pc cm$^{{-3}}$"]

                axtab.axis("off")
                table = axtab.table(
                    loc="center",
                    edges="closed",
                    cellLoc="center",
                    rowLabels=list(cells.keys()),
                    cellText=list(cells.values()),
                )
                table.auto_set_font_size(False)

            if len(hdr := self.extras) > 0:
                titleparts = []
                if (gtaccode := hdr.get("gtaccode", None)) is not None:
                    titleparts.append(f"GTAC Code: {gtaccode}")

                mjd = hdr.get("mjd", None)
                if mjd is not None:
                    timestamp = (
                        pytz.utc.localize(
                            cast(datetime, Time(mjd, format="mjd").to_datetime())
                        )
                        .astimezone(pytz.timezone("Asia/Kolkata"))
                        .isoformat()
                    )
                    titleparts.append(f"Detected at {timestamp}")

                if len(titleparts) > 0:
                    fig.suptitle("\n".join(titleparts))

            if show:
                uplt.show()
            if save:
                if not isinstance(save, str | Path):
                    save = f"{self.id}.png"
                fig.savefig(save, dpi=kwargs.get("dpi", 150))
            uplt.close(fig)


def readpandas(df: pd.DataFrame) -> list[Candy]:
    return [
        Candy(
            dm=float(np.asarray(row["dm"])),
            t0=float(np.asarray(row["t0"])),
            snr=float(np.asarray(row["snr"])),
            wbin=int(np.asarray(row["wbin"])),
            extras={"datafile": str(fn)} if not pd.isnull(fn := row["fn"]) else {},  # type: ignore
        )
        for _, row in df.iterrows()
    ]


def readyour(fn: str | Path) -> list[Candy]:
    return [
        Candy(
            dm=float(row["dm"]),
            snr=float(row["snr"]),
            t0=float(row["stime"]),
            wbin=int(row["width"]),
            extras={"datafile": str(fn)} if not pd.isnull(fn := row["file"]) else {},  # type: ignore
        )
        for _, row in pd.read_csv(fn).iterrows()
    ]


def readpresto(fn: str | Path) -> list[Candy]:
    return [
        Candy(
            dm=float(row[0]),
            t0=float(row[2]),
            wbin=int(row[3]),
            snr=float(row[1]),
        )
        for row in np.loadtxt(fn, usecols=(0, 1, 2, 4))
    ]


def readastroacc(fn: str | Path) -> list[Candy]:
    return [
        Candy(
            dm=float(row[0]),
            t0=float(row[1]),
            wbin=int(row[3]),
            snr=float(row[2]),
        )
        for row in np.fromfile(fn, dtype=np.float32).reshape(-1, 4)
    ]


def readtransientx(fn: str | Path) -> list[Candy]:
    items = []
    for _, row in pd.read_csv(
        fn,
        sep="\t",
        names=[
            "beam",
            "id",
            "stime",
            "dm",
            "width",
            "snr",
            "fh",
            "fl",
            "png",
            "ddplanid",
            "file",
        ],
    ).iterrows():
        t0 = float(row["stime"])
        hdr = readhdr(row["file"])
        t0 = (t0 - hdr["tstart"]) * 60 * 60 * 24
        wbin = int(float(row["width"]) / hdr["tsamp"])
        items.append(
            Candy(
                t0=t0,
                wbin=wbin,
                dm=float(row["dm"]),
                snr=float(row["snr"]),
                extras={"datafile": str(row["file"])},
            )
        )
    if len(items) > 0:
        return items
    else:
        raise CandiesError("DATAFILE NOT FOUND. ABORT.")


def readh5(fn: list[str | Path]) -> list[Candy]:
    return [Candy.load(_) for _ in fn]


def writepandas(items: list[Candy]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            (
                {
                    "dm": item.dm,
                    "t0": item.t0,
                    "snr": item.snr,
                    "wbin": item.wbin,
                    "fn": item.extras.get("datafile", pd.NA),
                }
            )
            for item in items
        ]
    )


def writeyour(items: list[Candy], fn: str | Path) -> None:
    pd.DataFrame(
        [
            (
                {
                    "file": str(item.extras.get("datafile", "")),
                    "snr": item.snr,
                    "stime": item.t0,
                    "width": item.wbin,
                    "dm": item.dm,
                    "label": 0,
                    "chan_mask_path": pd.NA,
                    "num_files": 1,
                }
            )
            for item in items
        ]
    ).to_csv(fn, index=False)


def writeh5(items: list[Candy], fn: str | Path | None = None) -> None:
    for ix, candy in enumerate(items):
        candy.save(fn=None if fn is None else f"{Path(fn).with_suffix('')}{ix}.h5")


@dataclass
class Candies(MutableSequence):
    items: list[Candy]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]

    def __delitem__(self, i):
        del self.items[i]

    def __setitem__(self, i, value):
        self.items[i] = value

    def insert(self, index, value: Candy):
        self.items.insert(index, value)

    @property
    def pandas(self) -> pd.DataFrame:
        return writepandas(self.items)

    @classmethod
    def load(cls, x) -> Self:
        if isinstance(x, str | Path):
            return cls(
                items={
                    ".csv": readyour,
                    ".dat": readastroacc,
                    ".json": readtransientx,
                    ".singlepulse": readpresto,
                }[Path(x).suffix](x)
            )
        elif isinstance(x, list):
            if all(isinstance(_, str | Path) for _ in x):
                return cls(items=readh5(x))
        elif isinstance(x, pd.DataFrame):
            return cls(items=readpandas(x))
        raise CandiesError("INVALID INPUT FORMAT. ABORT.")

    def save(self, x) -> None:
        if isinstance(x, str | Path):
            writers = {".h5": writeh5, ".csv": writeyour}
            if (writer := writers.get(Path(x).suffix)) is None:
                raise CandiesError("INVALID OUTPUT FORMAT. ABORT.")
            writer(self.items, x)
        elif isinstance(x, list) and all(isinstance(_, str | Path) for _ in x):
            for candy, fn in zip(self.items, x):
                candy.save(fn=fn)
        elif x is None:
            writeh5(self.items)
        else:
            raise CandiesError("INVALID OUTPUT FORMAT. ABORT.")

    def show(self):
        console = Console()
        table = Table(expand=False, padding=(0, 2, 0, 2))
        for i, item in enumerate(self.items):
            datafile = item.extras.get("datafile", None)
            if i == 0:
                if datafile is not None:
                    table.add_column("File")
                table.add_column("DM (in pc cm^-3)")
                table.add_column("Arrival time (in s)")
                table.add_column("SNR")
                table.add_column("Width (in bins)")
            fields = [] if datafile is None else [datafile]
            fields.extend(
                [
                    f"{item.dm:.2f}",
                    f"{item.t0:.2f}",
                    f"{item.snr:.2f}",
                    f"{item.wbin:d}",
                ]
            )
            table.add_row(*fields)
        console.print(table)


__all__ = [
    "Candies",
    "CandiesError",
    "Candy",
    "DMTransform",
    "Dedispersed",
    "Slice",
]
