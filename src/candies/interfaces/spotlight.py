from candies import OptDeps

if OptDeps.SHAZAM.installed:
    from dataclasses import dataclass
    from datetime import timedelta
    from pathlib import Path

    import astropy.units as uzi
    import numpy as np
    import pytz
    from astropy.coordinates import TETE, SkyCoord
    from astropy.time import Time
    from shazam.core import FRBRing  # type: ignore
    from typing_extensions import Self

    from candies.base import CandiesError, Candy, Slice
    from candies.interfaces.base import LiveInterface

    @dataclass
    class SPOTLIGHTLive(LiveInterface):
        @classmethod
        def load(cls) -> Self:
            ring = FRBRing("r")

            hdr = ring.header
            curblk = ring.curblk
            curtime = ring.timestamps[curblk % ring.maxblks]
            reftime = curtime - timedelta(seconds=curblk * ring.blktime)
            hdr["mjd"] = Time(
                pytz.timezone("Asia/Kolkata")
                .localize(reftime, is_dst=None)
                .astimezone(pytz.utc)
            ).mjd

            return cls(
                df=ring.df,
                dt=ring.dt,
                fh=ring.fh,
                nf=ring.nf,
                extras=hdr,
                nt=ring.blksamps,
                nbits=ring.nbits,
            )

        def slice(self, candy: Candy) -> Candy:
            ring = FRBRing("r")

            width = candy.wbin * self.dt
            maxdelay = 4.1488064239e3 * candy.dm * (self.fl**-2 - self.fh**-2)
            tbeg, tend = candy.t0 - maxdelay - width, candy.t0 + maxdelay + width
            try:
                data = np.asarray(
                    ring.getslice(
                        tbeg=tbeg,
                        tend=tend,
                        beam=candy.beam % ring.nbeamspernode,
                    )
                )
            except RuntimeError as ex:
                raise CandiesError(f"COULD NOT FETCH DATA: {ex!r}. ABORT.")
            data = np.ascontiguousarray(data.T)
            nf, nt = data.shape

            hdr = dict(self.extras)
            hdr["begmjd"] = hdr["mjd"] + (tbeg * uzi.s).to("day").value  # type: ignore
            hdr["endmjd"] = hdr["mjd"] + (tend * uzi.s).to("day").value  # type: ignore
            hdr["mjd"] = hdr["mjd"] + (candy.t0 * uzi.s).to("day").value  # type: ignore

            radians = uzi.rad
            ra = ring.beamras[candy.beam % ring.nbeamspernode]
            dec = ring.beamdecs[candy.beam % ring.nbeamspernode]
            coords = SkyCoord(
                ra * radians,
                dec * radians,
                frame=TETE(obstime=Time(hdr["mjd"], format="mjd")),
            ).transform_to("icrs")
            rah, ram, ras = coords.ra.hms  # type: ignore
            decd, decm, decs = coords.dec.dms  # type: ignore
            hdr["raj2000"] = f"{rah}h{ram}m{ras}s"
            hdr["decj2000"] = f"{decd}d{decm}m{decs}s"

            sliced = Slice(
                nf=nf,
                nt=nt,
                tbeg=tbeg,
                tend=tend,
                data=data,
                extras=hdr,
                fh=self.fh,
                fl=self.fl,
                bw=self.bw,
                df=self.df,
                dt=self.dt,
                nbits=self.nbits,
                fn=Path(f"{candy.id}.highres.h5"),
            )
            candy.sliced = sliced
            candy.extras["tbeg"] = sliced.tbeg
            candy.extras["tend"] = sliced.tend
            candy.extras = {**candy.extras, **sliced.extras}
            return candy


__all__ = ["SPOTLIGHTLive"]
