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
    from candies.interfaces.base import LiveInterface, padded

    @dataclass
    class SPOTLIGHTLive(LiveInterface):
        """
        Candidates' data from the FRB ring buffer in shared memory, written
        by the SPOTLIGHT beamformer pipeline. The keys of the ring's header
        and data segments default to the production ones.
        """

        hdrkey: int = 2031
        bufkey: int = 2032

        @classmethod
        def load(cls, hdrkey: int = 2031, bufkey: int = 2032) -> Self:
            ring = FRBRing(hdrkey, bufkey)

            hdr = ring.header
            curblk = ring.curblk
            curtime = ring.timestamps[curblk % ring.maxblks]
            reftime = curtime - timedelta(seconds=curblk * ring.blktime)
            hdr["mjd"] = Time(
                pytz.timezone("Asia/Kolkata")
                .localize(reftime, is_dst=None)
                .astimezone(pytz.utc)
            ).mjd

            interface = cls(
                df=ring.df,
                dt=ring.dt,
                fh=ring.fh,
                nf=ring.nf,
                extras=hdr,
                nt=ring.blksamps,
                nbits=ring.nbits,
                hdrkey=hdrkey,
                bufkey=bufkey,
            )
            vars(interface)["_ring"] = ring
            return interface

        @property
        def ring(self) -> FRBRing:
            """
            The ring, attached once and kept: attaching to its segments costs
            far more than fetching a slice. It is not pickled, so each joblib
            worker attaches its own.
            """
            if (ring := vars(self).get("_ring")) is None:
                ring = vars(self)["_ring"] = FRBRing(self.hdrkey, self.bufkey)
            return ring

        def __getstate__(self) -> dict:
            return {k: v for k, v in vars(self).items() if k != "_ring"}

        def __setstate__(self, state: dict) -> None:
            vars(self).update(state)

        def slice(self, candy: Candy) -> Candy:
            ring = self.ring

            # The ring holds samples from the start of the observation on, so
            # a window that starts before it is fetched from 0 and padded, as
            # files are. The data come time-major and are kept as a view.
            N0, NR = self.window(candy)
            n0 = max(N0, 0)
            try:
                block = np.asarray(
                    ring.getslice(
                        tbeg=n0 * self.dt,
                        tend=(N0 + NR) * self.dt,
                        beam=candy.beam % ring.nbeamspernode,
                    )
                )
            except RuntimeError as ex:
                raise CandiesError(f"COULD NOT FETCH DATA: {ex!r}. ABORT.")
            data = (block if n0 == N0 else padded(block, NR, n0 - N0)).T
            nf, nt = data.shape
            tbeg = N0 * self.dt
            tend = tbeg + (nt * self.dt)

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
