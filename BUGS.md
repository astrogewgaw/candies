# Known bugs

A TODO list of bugs found while reading the code, to fix later. The line numbers are from commit `a2857a9`. Status last checked on 2026-12-01 against `afdefae` plus the uncommitted changes in the working tree. Items marked **(verify)** look wrong from reading alone and need checking before anyone fixes them.

## Decisions needed

These open questions block some of the fixes below. Record each answer here, then fix the matching bug.

- [x] **`test_featurize` reference.** Regenerate `tests/data/test.h5` from the current code, or relax the DMT tolerance with a comment explaining why? (See the high-priority item for the findings.)
  *Answer:* regenerate it.
- [ ] **Ascending-frequency files (`foff > 0`).** Should the channels be flipped when the data is loaded or sliced, so that channel 0 is always `fh`? Or should such files be rejected with a `CandiesError`? Either way, someone first needs to confirm that features from such files are currently wrong.
- [ ] **`nf` that is below 256 or not a multiple of 256.** Raise a `CandiesError`, pad or interpolate up to 256 channels, or crop to a multiple of 256 before downsampling? If cropping, decide which band edge to drop.
- [x] **Bit depths other than 8.** Support 16- and 32-bit data in the SIGPROC and GMRT interfaces (byte offsets and `nt`), or reject them with a `CandiesError`? Also, should GMRT `nt` take `npol` into account?
  *Answer:* support them (the working tree now scales offsets and `nt` by `nbits // 8`). Still open: whether GMRT `nt` should take `npol` into account.
- [ ] **Writing `.fil` slices.** Set `size` in `Slice.store`, fix `priwo.writefil` upstream and pin a newer `priwo`, or change the default `storeformat` to `h5`?
- [ ] **`ra` / `dec` stored as floats in radians (SPOTLIGHT).** When writing `.fil`, should `Slice.store` convert them to SIGPROC `hhmmss.s` / `ddmmss.s` values, or skip them? Should the headers keep one convention (strings or radians) across interfaces?
- [x] **`Slice.store` (`.h5`) and `fl` / `bw`.** Write `fl` and `bw` as attributes, or derive them in `Slice.load` from `fh`, `df` and `nf`?
  *Answer:* write them as attributes.
- [x] **TransientX `stime`.** Is it an MJD or seconds from the start of the file? This decides whether a `* 86400` is missing. Should rows that fail to parse be logged instead of silently skipped?
  *Answer:* an MJD; the `* 86400` has been added. The current code has no `try`/`except` in the loop, so rows are no longer skipped silently.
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

- [x] **`SPOTLIGHTLive` cannot open the ring with current shazam.**
  `interfaces/spotlight.py:23`, `:46`
  It called `FRBRing("r")`, but shazam's `FRBRing` now takes `(hdrkey=2031, bufkey=2032)`, so `load` and `slice` raised `TypeError`.
  *Fixed:* `SPOTLIGHTLive.load(hdrkey, bufkey)` keeps the keys (default: the production ones) and `slice` reopens the ring with them.

- [x] **`SPOTLIGHTLive` slices are never padded.**
  `interfaces/spotlight.py:48-61`
  Unlike the file interfaces, it did not widen short slices to 256 downsampled samples, so the featurizer's central window started before the slice. It also failed for candidates within a sweep of the start of the observation, because shazam rejects `tbeg < 0`.
  *Fixed:* it uses the shared `Interface.window` and pads with per-channel medians, as the file interfaces do.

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

- [x] **`test_featurize` fails: the DMT no longer matches `tests/data/test.h5`.**
  `tests/test_featurize.py`
  The CPU featurizer reproduces the dedispersed data exactly, but the DM transform differs by up to 0.0138 (with values up to about 19.7), which is outside `np.allclose`'s default tolerance. Find out whether the reference came from an older version of the code (for example a different DM grid, rounding, or `fastmath` behaviour) and regenerate it deliberately, or relax the tolerance with a stated reason.
  *Findings:* the dedispersed image and the DM grid (`lodm`, `hidm`, `ddm`) match exactly, and the correlation is 0.99999999. Only 6 of the 256 DM rows differ by more than 1e-4 (rows 131, 143, 156, 176, 236, 243). This is `allshifts.astype(np.int32)` truncation: a last-bit change in the shift arithmetic moves a few (DM, channel) shifts across an integer boundary. Recomputing the DM grid in float64 changes just 9 of about 1M shifts and already gives differences of the same size (about 0.01). No variant tried (float64 grid, float64 per-DM shifts, NumPy-1-style float32 promotion) reproduces the reference bit for bit, so the reference was probably made with a different NumPy/numba version. Nothing in `featurize.py`'s maths has changed since `2ebdd57`. Decide whether to regenerate the reference or relax the tolerance.
  *Fixed:* regenerated `tests/data/test.h5` from the current code on 2026-12-01. Compared with the old file, `data_freq_time`, every root attribute and every `extras` attribute are identical. `data_dm_time` changed by at most 0.0138, and a `beam` attribute (0) was added. `test_featurize` and `test_classify` both pass.

## New: regressions in the uncommitted changes

- [x] **`Candy.load` raises `KeyError: 'beam'` on files written before `beam` was saved.**
  `base.py:442`
  `beam=int(attrs["beam"])` requires the attribute, but older `.h5` files, including `tests/data/test.h5`, lack it. `test_featurize::test_cpu` now fails with `KeyError: 'beam'` before it reaches the DMT comparison, `test_classify` breaks the same way, and `candies label` / `plot` fail on existing feature files.
  *Fix:* `beam=int(attrs.get("beam", 0))`.
  *Fixed and verified:* `test_classify` passes again, and `test_featurize` gets past loading and fails only at the known DMT comparison.

- [x] **`np.frombuffer` `count` is multiplied by the bytes per sample.**
  `interfaces/sigproc.py` and `interfaces/gmrt.py` (`slice`, all four cases)
  `offset` is in bytes, so scaling it by `nbits // 8` is correct. `count` is a number of items of `dtype`, so it must not be scaled. For 16- or 32-bit data each read returns 2–4× too many samples, so the slice is too long and `data[:, -N0:] = tempdata` fails on a shape mismatch. Near the end of a file the read raises `ValueError: buffer is smaller than requested size`. 8-bit data is unaffected.
  *Fix:* drop the `* (self.nbits // 8)` from every `count=`.
  *Fixed and verified* on synthetic 8-, 16- and 32-bit files. `nt` is correct, and the sliced values match the file in all four slicing cases for SIGPROC. GMRT matches in cases 1 and 3 but fails in 2A and 2B (see the next bug).

- [x] **`readtransientx` reads `hdr["mjd"]`, which `priwo.readhdr` never sets.**
  `base.py:683`
  `priwo.readhdr` returns the raw SIGPROC keys, so the start MJD is under `tstart`, and this raises `KeyError`. This was already broken at `a2857a9`, where the `try`/`except` swallowed the error for every row and the reader always ended with `DATAFILE NOT FOUND`. Now that the `try` is gone, the `KeyError` surfaces directly. (`readhdr` is also called twice per row.)
  *Fix:* use `hdr["tstart"]`.
  *Fixed and verified:* that line now runs, but the next one fails (see below).

- [x] **GMRT padding multiplies an integer array by float medians in place.**
  `interfaces/gmrt.py` (`slice`, cases 2A and 2B)
  `data = np.ones_like(tempdata, shape=...)` keeps the data's integer dtype, and `data *= medians[:, None]` (float64) then raises `UFuncTypeError: Cannot cast ufunc 'multiply' output from dtype('float64') to dtype('uint8')`. Every GMRT candidate whose window runs past the start of an 8- or 16-bit file fails to slice. 32-bit (float32) data works. Case 3 and `sigproc.py` are fine because they still use `np.ones_like(...) * medians`, which returns float64.
  *Fix:* go back to `data = np.ones_like(tempdata, shape=(self.nf, NR)) * medians[:, None]`, as in case 3.
  *Fixed and verified:* all four slicing cases now give correct values at 8, 16 and 32 bits for both GMRT and SIGPROC.

- [x] **`readtransientx` reads `readhdr(...)["dt"]`, which `priwo.readhdr` never sets.**
  `base.py:684`
  The SIGPROC key is `tsamp`, so this raises `KeyError: 'dt'`. Like the `mjd` bug, it was hidden by the old catch-all `except`.
  *Fix:* `wbin = int(float(row["width"]) / hdr["tsamp"])`, which also reuses `hdr` instead of reading the header a second time.
  *Fixed and verified:* a synthetic TransientX row at `tstart + 2 s` loads with `t0 = 2.0 s` (to within float64 MJD precision, about 1e-6 s) and the right `wbin`.

## Found while optimising the featurizer (`perf/featurize`)

- [x] **The featurizer kernels write out of bounds when `nt % td != 0`.**
  `featurize.py` (`calcdd` / `calcdmt`, CPU and GPU)
  `jjy = jj // td` reaches `ntred` for the last `nt % td` samples. With `boundscheck=False` on the CPU, and with no bounds checks on the GPU, the kernels then write into column 0 of the next row, or past the end of the buffer. When `ntred == 256` the crop starts at column 0, so the corrupted values end up in the features. `test_cpu_oracle[4099-32-...]` reproduces this.
  *Fixed:* the kernels now compute only the central 256 output samples, so the output index cannot reach `ntred`.

- [x] **GPU accumulators are never zeroed.**
  `featurize.py` (`GPUFeaturizer.run`)
  `cuda.device_array` returns uninitialised memory, like `np.empty`, but `calcdd` / `calcdmt` accumulate into it with `atomic.add`. The `cuda.close()` after every candidate probably hid this, because fresh contexts tend to hand back zeroed memory.
  *Fixed:* the outputs were first zeroed by a kernel. The kernels have since been rewritten to use one thread per output pixel, with no atomics, so every output is written exactly once. The context is now kept alive between candidates.

- [x] **The features depend on the CPU.**
  `featurize.py` (`perdmshifts` / `allshifts`, `znorm`)
  `test_featurize::test_cpu` passed or failed depending on which GitHub runner it got, with the same package versions (PR #10). There were two causes:
  1. `znorm` normalised in float32. `detrend` goes through LAPACK, whose OpenBLAS kernels differ by CPU. Forcing `OPENBLAS_CORETYPE` to Haswell, Zen, Sandybridge or Prescott changed the features by up to 2e-5 and failed `np.allclose`. This was the cause of the CI failures.
  2. The shifts were computed in float32 with `freqs**-2`. NumPy's SIMD `power` can round the last bit differently from correctly rounded arithmetic, and truncating to integers turns that into one-sample shifts.
  *Fixed:* `znorm` now computes in float64 and returns float32. All OpenBLAS core types now match to within one float32 bit. The shifts are computed in float64 using only `+ - * /`. `tests/data/test.h5` was regenerated on 2026-12-01. Compared with the previous reference, `data_freq_time` changed by at most 5e-6, and `data_dm_time` changed in 20 of 256 DM rows (shifts), by at most 0.0198, with correlation 0.99999997. All attributes are identical, and `test_classify` still gives a probability of 0.997.

## Medium priority: wrong metadata and silent misbehaviour

- [x] **`Slice.load` (`.h5`) reads `nbits` from `nt`.**
  `base.py:250`: `nbits=int(extras["nt"])` should be `extras["nbits"]`.
  *Fixed* in the working tree.

- [x] **`Slice.store` (`.fil`) writes the RA into `src_dej`.**
  `base.py:351`: `dec := self.extras.get("ra", None)` should be `get("dec", None)`.
  *Fixed* in the working tree.

- [x] **(verify) `Slice.store` (`.h5`) does not write `fl` or `bw`, but `Slice.load` needs them.**
  `base.py:~305-320` and `base.py:240-252`
  The round trip only works if those keys happen to be in `extras`. GMRT headers include them; SIGPROC headers from `priwo.readhdr` probably do not.
  *Fixed* in the working tree: `fl` and `bw` are now written as attributes.

- [x] **`Slice.load` (`.fil`) ignores the `fl` it has just computed.**
  `base.py:285`
  The ascending-frequency branch computes `fl`, but the constructor call recomputes it as `fh - bw + 0.5*df`, which is wrong for `foff > 0`.
  *Fixed* in the working tree: the computed `fl` is passed through.

- [ ] **(verify) Files with ascending frequency (`foff > 0`).**
  `interfaces/sigproc.py`, `base.py`
  The code adjusts `fh` and `fl`, but the data channels are never reversed. All the dedispersion code assumes channel 0 is `fh`, so features from such files would be dispersed the wrong way.

- [ ] **Channel downsampling assumes `nf` is a multiple of 256 and at least 256.**
  `featurize.py:155`
  `fd = int(nf / 256)`. If `nf < 256`, `fd == 0` and there is a division by zero in the kernels. If `nf` is not a multiple of 256, `nfred > 256` and the crop silently drops the high-index (lowest-frequency) channels.

- [x] **`make` and `wrap` write the raw slices to the current directory, not to `--out`.**
  `app/commands/make.py:52`, `app/commands/wrap.py:61`
  `store.py:36` gets this right: it prefixes the path with `storeto`.
  *Fixed* in the working tree.

- [x] **Broad `except KeyError` blocks in `make`, `wrap` and `store` hide unrelated errors.**
  `app/commands/make.py:47`, `wrap.py:51`, `store.py:37`
  Every `KeyError` raised during loading, slicing or featurizing is reported as `INVALID INTERFACE`.
  *Fix:* catch only around the `FileInterface[interface]` lookup.
  *Fixed* in the working tree: the `try` now wraps only `FileInterface[interface].load(...)`. A `KeyError` inside `load` itself (for example a missing GMRT header key) is still reported as `INVALID INTERFACE`.

- [x] **(verify) Time units in `readtransientx`.**
  `base.py:694`
  `t0 = stime - hdr["mjd"]` gives a difference in days if `stime` is an MJD, but `Candy.t0` is in seconds. A `* 86400` may be missing. Also, every exception in the loop is swallowed silently.
  *Fixed* in the working tree: the difference is multiplied by 86400. But see the new `hdr["mjd"]` bug below.

- [ ] **Candidates with no data file are silently dropped.**
  `app/commands/make.py`, `wrap.py`, `store.py`
  If `--datafile` is not given, rows with `fn = NaN` disappear in `df.groupby("fn")` with no warning.

- [ ] **Byte offsets and `nt` assume 8-bit data.** (partly fixed)
  `interfaces/sigproc.py` (`load` and `slice`), `interfaces/gmrt.py` (`slice`)
  `np.frombuffer(offset=...)` takes bytes, but the code passes `N0 * self.nf` samples. `SIGPROCFile.load` also computes `nt = (size - nskip) / nf` without `nbits`. For 16- or 32-bit files the slices start at the wrong place, and `nt` is 2–4× too large.
  *Status:* the working tree fixes `nt` in both interfaces and the byte `offset`s. But it also multiplies `count` by `nbits // 8`, and `count` is in items, not bytes. See the new regression below.

- [ ] **`Slice.store` (`.fil`) fails with the installed `priwo` (0.0.3).**
  `base.py` (`Slice.store`, case `".fil"`)
  `priwo.writefil` reads `meta["size"]`, but neither the header dict nor `writehdr` sets it, so the call raises `KeyError: 'size'`. This breaks `candies store -sfmt fil` and `-s` (whose default format is `fil`) in `make` and `wrap`.

- [ ] **`Slice.store` (`.fil`) crashes when `ra` / `dec` are not `hms` / `dms` strings.**
  `base.py` (`Slice.store`, case `".fil"`)
  Headers from SPOTLIGHT, such as `tests/data/test.highres.h5`, store `ra` / `dec` as floats in radians. `re.split` then raises `TypeError: cannot use a string pattern on a bytes-like object`. The message is misleading: numpy floats support the buffer protocol, so `re` treats them as bytes.

## Low priority

- [x] `Candy.save` and `Candy.load` do not round-trip `beam`. *Fixed* in the working tree, but see the new regression below.
- [ ] `classify.py:156`: `modeldir.mkdir(exist_ok=True)` has no `parents=True`, so it fails if `$ONNX_HOME`'s parent does not exist.
- [ ] The default model cache directory is misspelled `~/onxxmodels` in `classify.onnxdir`. Fixing it needs a migration step or a fallback lookup so existing downloads are not orphaned.
- [x] `src/candies/app/` has no `__init__.py`. It works as a namespace package, but any `candies/app.py` will shadow it and break the CLI. Adding `__init__.py` makes this robust. *Fixed* in `afdefae`; `CLAUDE.md` has been updated to match.
- [ ] `Candy.plot(showdd=False, showdmt=False)` (table only) crashes with `LinAlgError: Singular matrix` in `savefig`, while ultraplot lays out the suptitle against the table axes. The CLI never makes this call, but the API allows it.
