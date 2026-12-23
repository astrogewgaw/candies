import shutil

import h5py as h5
import numpy as np
import pytest

from candies.app.commands.plot import plot
from candies.base import Candy


@pytest.mark.parametrize("njobs", [1, 2])
def test_plot(datadir, tmp_path, njobs):
    fns = []
    for ix in range(3):
        fn = tmp_path / f"cand{ix}.h5"
        shutil.copy(datadir / "test.h5", fn)
        with h5.File(fn, "a") as f:
            f.attrs["t0"] = float(np.asarray(f.attrs["t0"])) + ix
        fns.append(fn)
    outdir = tmp_path / "out"
    outdir.mkdir()
    plot(fns, saveto=outdir, njobs=njobs)
    pngs = sorted(outdir.glob("*.png"))
    assert len(pngs) == 3
    assert all(png.stat().st_size > 0 for png in pngs)


def test_plot_skips_bad_file(datadir, tmp_path):
    bad = tmp_path / "bad.h5"
    bad.write_bytes(b"not an hdf5 file")
    plot([bad, datadir / "test.h5"], saveto=tmp_path)
    assert len(list(tmp_path.glob("*.png"))) == 1


def test_plot_table_only(datadir, tmp_path):
    fn = tmp_path / "table.png"
    candy = Candy.load(datadir / "test.h5")
    candy.plot(show=False, showdd=False, showdmt=False, save=fn)
    assert fn.stat().st_size > 0
