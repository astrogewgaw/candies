from pathlib import Path
from typing import Annotated

from cyclopts import Parameter
from cyclopts.types import ExistingDirectory, ExistingFile, NonNegativeInt
from cyclopts.validators import Number


def plotone(fn: Path, saveto: Path, dpi: int, save: bool, show: bool) -> bool:
    import matplotlib

    from candies.base import Candy
    from candies.logging import log

    if not show:
        matplotlib.use("agg")
    try:
        candy = Candy.load(fn)
        candy.plot(
            dpi=dpi,
            show=show,
            save=saveto / f"{candy.id}.png" if save else False,
        )
    except Exception as ex:  # noqa: BLE001
        log.error(f"Plotting failed for {fn}. ERROR: {ex!r}.")
        return False
    return True


def plot(
    candidates: list[ExistingFile],
    save: bool = True,
    show: bool = False,
    dpi: NonNegativeInt = 96,
    saveto: ExistingDirectory | None = None,
    njobs: Annotated[int, Parameter(alias="-n", validator=Number(gte=-1))] = 1,
):
    from joblib import Parallel, delayed
    from rich.progress import track

    saveto = Path.cwd() if saveto is None else Path(saveto)

    # Interactive windows need the main process, so showing forces serial plotting.
    if show or njobs == 1:
        results = (plotone(fn, saveto, dpi, save, show) for fn in candidates)
    else:
        results = Parallel(n_jobs=njobs, return_as="generator_unordered")(
            delayed(plotone)(fn, saveto, dpi, save, show) for fn in candidates
        )
    for _ in track(
        results,
        transient=True,
        total=len(candidates),
        description="Plotting...",
    ):
        pass


__all__ = ["plot"]
