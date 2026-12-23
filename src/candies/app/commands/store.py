from pathlib import Path
from typing import Annotated, Literal

from cyclopts import Parameter
from cyclopts.types import ExistingDirectory, ExistingFile

StoreFormats = Literal["fil", "h5"]
InterfaceOptions = Literal["gmrt", "sigproc"]


def store(
    candidates: list[ExistingFile],
    datafile: ExistingFile | None = None,
    storeto: ExistingDirectory | None = None,
    interface: Annotated[InterfaceOptions, Parameter(alias="-i")] = "sigproc",
    storeformat: Annotated[StoreFormats, Parameter(name=["-fmt", "--format"])] = "fil",
):
    from rich.progress import track

    from candies.app.datafiles import bydatafile
    from candies.base import Candies, CandiesError
    from candies.interfaces import FileInterface

    if storeto is None:
        storeto = Path.cwd()

    for fn, group in bydatafile(Candies.load(candidates), datafile):
        try:
            face = FileInterface[interface].load(fn=fn)
        except KeyError:
            raise CandiesError("INVALID INTERFACE. ABORT.")
        for candy in track(
            transient=True,
            description="Storing...",
            sequence=Candies.load(group),
        ):
            candy = face.slice(candy)
            sliced = candy.sliced
            if sliced is not None:
                sliced.store(storeto / f"{candy.id}.highres.{storeformat}")


__all__ = ["store"]
