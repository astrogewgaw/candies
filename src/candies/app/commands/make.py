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

    from candies.base import Candies, CandiesError
    from candies.featurize import featurize
    from candies.interfaces import FileInterface

    if out is None:
        out = Path.cwd()

    df = Candies.load(candidates).pandas
    if datafile is not None:
        df["fn"] = df["fn"].fillna(str(datafile))

    for fn, group in df.groupby("fn"):
        try:
            made = []
            for _, batch in group.groupby(np.arange(len(group)) // batchsize):
                made.extend(
                    featurize(
                        zoom=zoom,
                        njobs=njobs,
                        gpuid=gpuid,
                        store=storebursts,
                        candies=Candies.load(batch),
                        interface=FileInterface[interface].load(fn=str(fn)),
                    )
                )
        except KeyError:
            raise CandiesError("INVALID INTERFACE. ABORT.")
        for candy in Candies(items=made):
            candy.save(fn=out)
            if storebursts:
                candy.sliced.store(f"{candy.id}.highres.{storeformat}")


__all__ = ["make"]
