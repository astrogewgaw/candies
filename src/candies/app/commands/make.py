from pathlib import Path
from typing import Annotated, Literal

from cyclopts import Parameter
from cyclopts.types import ExistingDirectory, ExistingFile, PositiveInt
from cyclopts.validators import Number

StoreFormats = Literal["fil", "h5"]
InterfaceOptions = Literal["gmrt", "sigproc"]


def make(
    candidates: ExistingFile,
    datafile: ExistingFile | None = None,
    zoom: Annotated[bool, Parameter(alias="-z")] = True,
    storebursts: Annotated[bool, Parameter(alias="-s")] = False,
    batchsize: Annotated[PositiveInt, Parameter(alias="-b")] = 100,
    out: Annotated[ExistingDirectory, Parameter(alias="-o")] | None = None,
    storeformat: Annotated[StoreFormats, Parameter(alias="-sfmt")] = "fil",
    interface: Annotated[InterfaceOptions, Parameter(alias="-i")] = "sigproc",
    njobs: Annotated[int, Parameter(alias="-n", validator=Number(gte=-1))] = 1,
    gpuid: Annotated[int, Parameter(alias="-g", validator=Number(gte=-1))] = -1,
):
    import numpy as np

    from candies.app.datafiles import bydatafile
    from candies.base import Candies, CandiesError
    from candies.featurize import featurize
    from candies.interfaces import FileInterface

    if out is None:
        out = Path.cwd()

    for fn, group in bydatafile(Candies.load(candidates), datafile):
        try:
            face = FileInterface[interface].load(fn=fn)
        except KeyError:
            raise CandiesError("INVALID INTERFACE. ABORT.")
        made = []
        for _, batch in group.groupby(np.arange(len(group)) // batchsize):
            made.extend(
                featurize(
                    zoom=zoom,
                    njobs=njobs,
                    gpuid=gpuid,
                    interface=face,
                    store=storebursts,
                    candies=Candies.load(batch),
                )
            )
        for candy in Candies(items=made):
            candy.save(fn=out)
            if storebursts:
                candy.sliced.store(out / f"{candy.id}.highres.{storeformat}")


__all__ = ["make"]
