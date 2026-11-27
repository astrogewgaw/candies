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

    from candies.base import Candies, CandiesError
    from candies.interfaces import FileInterface

    if storeto is None:
        storeto = Path.cwd()

    candies = Candies.load(candidates)

    df = candies.pandas
    if datafile is not None:
        df["fn"] = df["fn"].fillna(str(datafile))

    for fn, group in df.groupby("fn"):
        try:
            for candy in track(
                transient=True,
                description="Storing...",
                sequence=Candies.load(group),
            ):
                candy = FileInterface[interface].load(fn=str(fn)).slice(candy)
                sliced = candy.sliced
                if sliced is not None:
                    sliced.store(storeto / f"{candy.id}.highres.{storeformat}")
        except KeyError:
            raise CandiesError("INVALID INTERFACE. ABORT.")


__all__ = ["store"]
