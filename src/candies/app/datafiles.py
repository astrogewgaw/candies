from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

    from candies.base import Candies


def bydatafile(
    candies: "Candies", datafile: Path | None = None
) -> "Iterable[tuple[str, pd.DataFrame]]":
    """
    Group candidates by data file. `datafile` is used for those that do not name
    one; without it they cannot be processed, so they are skipped with a warning.
    """
    import numpy as np
    import pandas as pd

    from candies.logging import log

    df = candies.pandas
    if datafile is not None:
        df["fn"] = df["fn"].fillna(str(datafile))
    if (nskip := int(np.count_nonzero(pd.isna(df["fn"])))) > 0:
        log.warning(
            f"Skipping {nskip} of {len(df)} candidates: they name no data file. "
            "Use --datafile to provide one."
        )
    for fn, group in df.groupby("fn"):
        yield str(fn), group


__all__ = ["bydatafile"]
