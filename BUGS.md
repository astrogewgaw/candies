# Known bugs

A TODO list of bugs found while reading the code, to fix later. The line numbers are from commit `a2857a9`. Items marked **(verify)** look wrong from reading alone and need checking before anyone fixes them.

## Decisions needed

These open questions block some of the fixes below. Record each answer here, then fix the matching bug.

- [ ] **`test_featurize` reference.** Regenerate `tests/data/test.h5` from the current code, or relax the DMT tolerance with a comment explaining why? (See the high-priority item for the findings.)
- [ ] **Ascending-frequency files (`foff > 0`).** Should the channels be flipped when the data is loaded or sliced, so that channel 0 is always `fh`? Or should such files be rejected with a `CandiesError`? Either way, someone first needs to confirm that features from such files are currently wrong.
- [ ] **`nf` that is below 256 or not a multiple of 256.** Raise a `CandiesError`, pad or interpolate up to 256 channels, or crop to a multiple of 256 before downsampling? If cropping, decide which band edge to drop.
- [ ] **Bit depths other than 8.** Support 16- and 32-bit data in the SIGPROC and GMRT interfaces (byte offsets and `nt`), or reject them with a `CandiesError`? Also, should GMRT `nt` take `npol` into account?
- [ ] **Writing `.fil` slices.** Set `size` in `Slice.store`, fix `priwo.writefil` upstream and pin a newer `priwo`, or change the default `storeformat` to `h5`?
- [ ] **`ra` / `dec` stored as floats in radians (SPOTLIGHT).** When writing `.fil`, should `Slice.store` convert them to SIGPROC `hhmmss.s` / `ddmmss.s` values, or skip them? Should the headers keep one convention (strings or radians) across interfaces?
- [ ] **`Slice.store` (`.h5`) and `fl` / `bw`.** Write `fl` and `bw` as attributes, or derive them in `Slice.load` from `fh`, `df` and `nf`?
- [ ] **TransientX `stime`.** Is it an MJD or seconds from the start of the file? This decides whether a `* 86400` is missing. Should rows that fail to parse be logged instead of silently skipped?
- [ ] **Candidates with no data file.** If `--datafile` is not given and a row has no `fn`, should it be a warning, a `CandiesError`, or still silently dropped?
- [ ] **Model cache directory.** Rename `~/onxxmodels` to `~/onnxmodels` with a fallback lookup or migration, or keep the misspelling for good?

## High priority: wrong results or crashes in normal use

- [x] **Interfaces change the shared header on every slice, so MJDs drift.**
  `interfaces/sigproc.py:172`, `interfaces/gmrt.py:188`, `interfaces/spotlight.py:66`
  `hdr = self.extras` is an alias, not a copy. As a result, `hdr["mjd"] += t0` piles up across every candidate sliced from the same interface object, and it does so in all three interfaces. Every candidate after the first in a batch gets the wrong `mjd`, `begmjd` and `endmjd`, and therefore the wrong `Candy.id` and file name. All `Slice.extras` and `candy.extras` objects also end up sharing a single dict.
  *Fix:* `hdr = dict(self.extras)` (or `copy.deepcopy`).
  *Fixed:* `hdr = dict(self.extras)` in all three interfaces.

- [x] **`GMRTFile.load` always fails: `hdr["nt"]` is never set.**
  `interfaces/gmrt.py:84`
  The header parser never fills in `nt`, so `load` raises `KeyError`. `make`, `wrap` and `store` catch that error and report `INVALID INTERFACE`.
  *Fix:* compute `nt` from the file size: `fn.stat().st_size // (nf * nbits // 8)`.

- [x] **`wrap` featurizes the whole group again for every batch.**
  `app/commands/wrap.py:47`
  It passes `Candies.load(group)` where `Candies.load(batch)` is meant. With more than `batchsize` candidates, every candidate is featurized and classified more than once, and the output files are duplicated or overwritten.

- [x] **`Candies.save` always raises.**
  `base.py:830`
  None of the branches returns, so control falls through to `raise CandiesError("INVALID OUTPUT FORMAT. ABORT.")` even after a successful save. This breaks `candies list --save`. The `list[path]` branch also passes a list as `fn` to `writeh5`, which then calls `Path(list)`.

- [x] **A failed featurization is logged as a success, and the candy carries on with no features.**
  `featurize.py:170-175`
  After an exception, `__call__` still logs "succeeded" and returns the candy with `dedispersed` / `dmtransform` set to `None`. The next steps then crash: `classify.batchify` raises `AttributeError`, and `candy.sliced.store` also fails because `sliced` may be `None`.
  *Fix:* put the success log in an `else:` block, and have `featurize()` filter out or mark failed candies.
  *Fixed:* `__call__` returns `None` on failure, and `featurize()` drops those candies.

- [x] **`classify` passes `device_id="-1"` to the CUDA or ROCm provider.**
  `classify.py:150,152`
  On a machine with `onnxruntime-gpu` installed, the default `gpuid=-1` (meaning CPU) is passed to the GPU provider as an invalid device id.
  *Fix:* add the GPU provider only when `gpuid >= 0`.

- [x] **`SPOTLIGHTLive.slice`: an invalid format spec hides the real error.**
  `interfaces/spotlight.py:62`
  `{ex:r}` raises `ValueError: Invalid format specifier`. It should be `{ex!r}`.

- [x] **GMRT edge padding builds the wrong array.**
  `interfaces/gmrt.py:165` (case 2B: candidate window longer than the file at both ends)
  `np.ones_like((self.nf, NR))` creates an array of length 2, not shape `(nf, NR)`.
  *Fix:* use `np.ones((self.nf, NR), dtype=tempdata.dtype)`. The matching line in `sigproc.py` uses `np.ones` but defaults to float64. Check that it is fine too.
  *Fixed:* `np.ones_like(tempdata, shape=(self.nf, NR))`, as in the other padding branches. `sigproc.py` is fine: every padded branch multiplies by the float64 medians, so all of them return float64 anyway.

- [x] **`pytz` is imported but not declared as a dependency.**
  `base.py:8` (and in `interfaces/spotlight.py`)
  In an environment built only from `pyproject.toml`, `import candies.base` fails with `ModuleNotFoundError: No module named 'pytz'`, and so do the whole package and the test suite.
  *Fix:* add `pytz` to `dependencies`, or switch to the standard library's `zoneinfo`.
  *Fixed:* in `08e2a08`.

- [ ] **`test_featurize` fails: the DMT no longer matches `tests/data/test.h5`.**
  `tests/test_featurize.py`
  The CPU featurizer reproduces the dedispersed data exactly, but the DM transform differs by up to 0.0138 (with values up to about 19.7), which is outside `np.allclose`'s default tolerance. Find out whether the reference came from an older version of the code (for example a different DM grid, rounding, or `fastmath` behaviour) and regenerate it deliberately, or relax the tolerance with a stated reason.
  *Findings:* the dedispersed image and the DM grid (`lodm`, `hidm`, `ddm`) match exactly, and the correlation is 0.99999999. Only 6 of the 256 DM rows differ by more than 1e-4 (rows 131, 143, 156, 176, 236, 243). This is `allshifts.astype(np.int32)` truncation: a last-bit change in the shift arithmetic moves a few (DM, channel) shifts across an integer boundary. Recomputing the DM grid in float64 changes just 9 of about 1M shifts and already gives differences of the same size (about 0.01). No variant tried (float64 grid, float64 per-DM shifts, NumPy-1-style float32 promotion) reproduces the reference bit for bit, so the reference was probably made with a different NumPy/numba version. Nothing in `featurize.py`'s maths has changed since `2ebdd57`. Decide whether to regenerate the reference or relax the tolerance.

## Medium priority: wrong metadata and silent misbehaviour

- [ ] **`Slice.load` (`.h5`) reads `nbits` from `nt`.**
  `base.py:250`: `nbits=int(extras["nt"])` should be `extras["nbits"]`.

- [ ] **`Slice.store` (`.fil`) writes the RA into `src_dej`.**
  `base.py:351`: `dec := self.extras.get("ra", None)` should be `get("dec", None)`.

- [ ] **(verify) `Slice.store` (`.h5`) does not write `fl` or `bw`, but `Slice.load` needs them.**
  `base.py:~305-320` and `base.py:240-252`
  The round trip only works if those keys happen to be in `extras`. GMRT headers include them; SIGPROC headers from `priwo.readhdr` probably do not.

- [ ] **`Slice.load` (`.fil`) ignores the `fl` it has just computed.**
  `base.py:285`
  The ascending-frequency branch computes `fl`, but the constructor call recomputes it as `fh - bw + 0.5*df`, which is wrong for `foff > 0`.

- [ ] **(verify) Files with ascending frequency (`foff > 0`).**
  `interfaces/sigproc.py`, `base.py`
  The code adjusts `fh` and `fl`, but the data channels are never reversed. All the dedispersion code assumes channel 0 is `fh`, so features from such files would be dispersed the wrong way.

- [ ] **Channel downsampling assumes `nf` is a multiple of 256 and at least 256.**
  `featurize.py:155`
  `fd = int(nf / 256)`. If `nf < 256`, `fd == 0` and there is a division by zero in the kernels. If `nf` is not a multiple of 256, `nfred > 256` and the crop silently drops the high-index (lowest-frequency) channels.

- [ ] **`make` and `wrap` write the raw slices to the current directory, not to `--out`.**
  `app/commands/make.py:52`, `app/commands/wrap.py:61`
  `store.py:36` gets this right: it prefixes the path with `storeto`.

- [ ] **Broad `except KeyError` blocks in `make`, `wrap` and `store` hide unrelated errors.**
  `app/commands/make.py:47`, `wrap.py:51`, `store.py:37`
  Every `KeyError` raised during loading, slicing or featurizing is reported as `INVALID INTERFACE`.
  *Fix:* catch only around the `FileInterface[interface]` lookup.

- [ ] **(verify) Time units in `readtransientx`.**
  `base.py:694`
  `t0 = stime - hdr["mjd"]` gives a difference in days if `stime` is an MJD, but `Candy.t0` is in seconds. A `* 86400` may be missing. Also, every exception in the loop is swallowed silently.

- [ ] **Candidates with no data file are silently dropped.**
  `app/commands/make.py`, `wrap.py`, `store.py`
  If `--datafile` is not given, rows with `fn = NaN` disappear in `df.groupby("fn")` with no warning.

- [ ] **Byte offsets and `nt` assume 8-bit data.**
  `interfaces/sigproc.py` (`load` and `slice`), `interfaces/gmrt.py` (`slice`)
  `np.frombuffer(offset=...)` takes bytes, but the code passes `N0 * self.nf` samples. `SIGPROCFile.load` also computes `nt = (size - nskip) / nf` without `nbits`. For 16- or 32-bit files the slices start at the wrong place, and `nt` is 2–4× too large.

- [ ] **`Slice.store` (`.fil`) fails with the installed `priwo` (0.0.3).**
  `base.py` (`Slice.store`, case `".fil"`)
  `priwo.writefil` reads `meta["size"]`, but neither the header dict nor `writehdr` sets it, so the call raises `KeyError: 'size'`. This breaks `candies store -sfmt fil` and `-s` (whose default format is `fil`) in `make` and `wrap`.

- [ ] **`Slice.store` (`.fil`) crashes when `ra` / `dec` are not `hms` / `dms` strings.**
  `base.py` (`Slice.store`, case `".fil"`)
  Headers from SPOTLIGHT, such as `tests/data/test.highres.h5`, store `ra` / `dec` as floats in radians. `re.split` then raises `TypeError: cannot use a string pattern on a bytes-like object`. The message is misleading: numpy floats support the buffer protocol, so `re` treats them as bytes.

## Low priority

- [ ] `Candy.save` and `Candy.load` do not round-trip `beam`.
- [ ] `classify.py:156`: `modeldir.mkdir(exist_ok=True)` has no `parents=True`, so it fails if `$ONNX_HOME`'s parent does not exist.
- [ ] The default model cache directory is misspelled `~/onxxmodels` in `classify.onnxdir`. Fixing it needs a migration step or a fallback lookup so existing downloads are not orphaned.
- [ ] `src/candies/app/` has no `__init__.py`. It works as a namespace package, but any `candies/app.py` will shadow it and break the CLI. Adding `__init__.py` makes this robust.
