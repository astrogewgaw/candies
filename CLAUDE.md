# CLAUDE.md

This file gives Claude Code (claude.ai/code) guidance for working in this repository.

## What this project is

`candies` processes **FRB / single-pulse candidates** from radio telescope search pipelines. For each candidate burst it:

1. **Slices** the raw filterbank data around the burst. The window spans the dispersion sweep plus the burst width, padded to at least 256 (downsampled) time samples.
2. **Featurizes** the slice into two 256×256 images:
   - the **dedispersed dynamic spectrum** (frequency × time), and
   - the **DM transform** (DM × time, 256 trial DMs around the candidate DM).
3. **Classifies** the features as a genuine astrophysical event or RFI, using FETCH models exported to ONNX.

History: the project started from `your_candmaker.py` and `your_h5plotter.py` in [YOUR](https://github.com/thepetabyteproject/your), and it produced features for [FETCH](https://github.com/devanshkv/fetch). It now also includes the ONNX branch of FETCH (https://github.com/devanshkv/fetch/tree/onnx), so classification happens here and FETCH/TensorFlow is not needed at runtime. Keep the feature format compatible with FETCH: shapes, normalisation and the HDF5 dataset names `data_freq_time` and `data_dm_time`.

## Commands

```bash
just install          # pip install -e . (then cleans build artefacts)
just clean            # remove build/cache dirs (uses `fd`)
pytest                # run all tests
pytest tests/test_featurize.py::test_cpu   # single test
CANDIES_DEBUG=1 candies ...                # enable DEBUG-level logging
just bench            # asv run HEAD^!  (benchmarks in benchmarks/, config in asv.conf.json)
just bench-compare    # asv continuous dev HEAD
asv run --python=same --quick              # fast check against the current env
```

asv keeps its environments and results in `.asv/` (git-ignored). Benchmarks only use the public API (`Featurizer[...]`, `znorm`), so they run on old commits too. GPU benchmarks are skipped when CUDA is unavailable.

CI (`.github/workflows/`), CPU-only for now:
- `tests.yml` runs `pytest` on every push and PR.
- `benchmarks.yml` runs asv on every pushed commit. It stores the results on the `asv-results` branch, and GitHub Pages serves the HTML report from that branch's `docs/` folder. On PRs into `dev`, it posts an informational `asv continuous` comparison to the job summary.

The version comes from git tags via `setuptools_scm`, which writes `src/candies/_version.py`. Do not edit that file.

`tests/test_classify.py` downloads ONNX model `a` (~115 MB) from Zenodo on its first run.

### CLI (`candies`, built with cyclopts, entry point `candies.app.run:app`)

| Command | Purpose |
|---|---|
| `candies make <cands> [--datafile F]` | slice + featurize → one `<id>.h5` per candidate |
| `candies label <h5...> [-m a..k]` | classify existing feature `.h5` files, rewrite them with label/probability |
| `candies wrap <cands> [--datafile F]` | make + label in one pass |
| `candies plot <h5...> [-n N]` | render candidate PNGs (dedispersed + DMT + info table); `-n` plots in parallel, one file per joblib task |
| `candies store <cands>` | write just the raw slice (`.highres.fil` / `.highres.h5`) |
| `candies list <cands...>` | print a candidate table / export to CSV |

Common flags: `-g/--gpuid` (`-1` = CPU), `-n/--njobs` (joblib), `-i/--interface` (`sigproc`|`gmrt`), `-z/--zoom`, `-s/--storebursts`.

Each command module imports its heavy dependencies **inside the function body**. This lazy loading keeps CLI start-up fast, so keep new commands lazy too. The same goes for the library: `base.py` imports ultraplot only inside the `plot` methods, because plotting libraries take about 0.5 s to import, and every `make`/`wrap` run and joblib worker would pay for them. Register each new command in `app/run.py` as a `"module:function"` string.

## Architecture (`src/candies/`)

- **`base.py`**: the core data model.
  - `Candy` holds `dm`, `t0` (in s), `wbin` (width in samples), `snr`, `label`, `probability`, the optional `sliced` / `dedispersed` / `dmtransform`, and an `extras` header dict. Its `id` is `MJD…_T…_DM…_SNR…` and is used as the output filename.
  - `Candies` is a `MutableSequence[Candy]`. `Candies.load` dispatches on the input type and file suffix to `readers`: `.csv`→YOUR, `.singlepulse`→PRESTO, `.dat`→AstroAccelerate, `.json`→TransientX, `list[path]`→candies `.h5`, and `DataFrame`→pandas. `save` uses `writers` in the same way. Both are `autoregistry.Registry` instances, so you add a format by defining `read<name>` / `write<name>`.
  - `Slice` holds raw data with shape `(nf, nt)`. It loads from and stores to `.fil` or `.h5`.
  - `Dedispersed` and `DMTransform` are the two feature products, each with `load`, `save` and `plot` methods. The HDF5 layout: root attrs on the candidate, an `extras` group, `data_freq_time` (stored **transposed**, i.e. time × freq, as FETCH expects), and `data_dm_time`. `Candy.save` opens the file once and hands it to the products' `save` methods (which also take a path). Every dataset, stored slices included, is written with `COMPRESSION` (gzip level 4 with the shuffle filter).
- **`interfaces/`**: data sources. `Interface` is an autoregistry base. `FileInterface` subclasses are looked up as `FileInterface["sigproc"]` / `["gmrt"]`.
  - `SIGPROCFile` reads `.fil` via `priwo` and mmap.
  - `GMRTFile` reads a raw GMRT file with a sidecar `.hdr` text header.
  - `SPOTLIGHTLive` is a `LiveInterface` that reads from the SPOTLIGHT FRB ring buffer through shazam's `FRBRing(hdrkey, bufkey)`. `load(hdrkey=2031, bufkey=2032)` takes the ring's keys; the defaults are the production ones, and tests use private keys. It keeps the ring attached between slices, but not when pickled, so each joblib worker attaches its own. It is only importable when the optional `shazam` package is installed; see `OptDeps` in `__init__.py`.
  - Each interface's `slice(candy)` attaches a `Slice` to the candy and merges the header into `candy.extras`. The window comes from the shared `Interface.window`. Slices are **time-major blocks returned as `(nf, nt)` views** (for SIGPROC and GMRT, zero-copy views of the mmap), not contiguous copies: never `np.ascontiguousarray` them on the hot path, since the featurizers gather only the windows they need. Windows that run past the data's edges are padded with per-channel medians (`padded`; `medians` counts values for uint8 data), in float32 for integer data of up to 16 bits and in float64 otherwise.
- **`featurize.py`**: `Featurizer` is an autoregistry dataclass with two implementations. `CPUFeaturizer` uses numba `@njit` kernels. `GPUFeaturizer` uses numba CUDA kernels with one thread per output pixel and no atomics.
  - Both downsample in frequency to 256 channels (`fd = nf // 256`) and in time by `td = max(1, wbin // 2)`. The kernels compute only the central 256 output samples. When `td > 1`, the DM transform first builds per-channel boxcar sums of width `td`, stored by phase (`cpuboxcar` / `gpuboxcar`), so that its cost does not grow with `td`. Below a threshold the direct kernel is faster and is used instead: `td == 1` on the CPU, `td < GPUBOXCARMINTD` (4) on the GPU. Both then apply `znorm`: detrend each row, subtract the median, and divide by the standard deviation, in float64, returning float32.
  - Both paths gather only the per-channel windows that the kernels read (`layout` / `compact`) into an `(nf, ntc)` array, with starts relative to those windows. With zoom this is a few percent of the slice; it falls back to the whole slice when the windows would not be shorter. Slices are usually time-major blocks viewed as `(nf, nt)`, so the gather is also the transpose. The GPU path gathers into a reused pinned buffer and builds the DMT starts on the device (`gpustarts`).
  - With `zoom=True`, the DM range is `dm ± deltadm`, where `deltadm` is derived from the S/N-loss criterion (`snratio`). Otherwise the range is `0..2·dm`.
  - `featurize()` fans out over candidates with joblib. CPU jobs are processes, and each gets `ncores // njobs` numba threads (`Featurizer.nthreads`). The CPU kernels and gathers use `prange` over outputs that don't interact, each computed by one thread in a fixed order, so results don't depend on the thread count. GPU jobs are threads sharing one CUDA context, with thread-local device selection and pinned buffers; they use the serial, GIL-free gathers (`compact(..., parallel=False)`), because numba's default thread pool can't be entered from several threads at once.
  - The dispersion constant is `4.1488064239e3` (MHz² s). Frequencies always run from `fh` down to `fl`.
- **`classify.py`**: the ONNX classifier. `REGISTRY` maps model ids `a`–`k` to Zenodo URLs and MD5 hashes. Models are cached in `$ONNX_HOME`, or in `~/onnxmodels` when that variable is unset. Older versions misspelled it `~/onxxmodels`; `onnxdir` still uses that folder when it is the only one there. Inputs are batches of shape `(B, 256, 256, 1)`, where input 0 is the dedispersed image and input 1 is the DMT. `probability = output[:, 1]` and `label = probability >= 0.5`. The execution provider is CUDA, then ROCm, then CPU, in that order of preference. GPU providers are added only when `gpuid >= 0`.
- **`logging.py`**: structlog setup. It renders pretty console output on a TTY or in IPython and JSON otherwise.

## Conventions

- Short, lowercase, run-together names (`nf`, `nt`, `df`, `dt`, `fh`, `fl`, `bw`, `wbin`, `lodm`, `hidm`, `ddm`, `ndms`). Match this style.
- Errors are raised as `CandiesError` with ALL-CAPS messages ending in `ABORT.`
- Dataclasses and `autoregistry` registries are used throughout. Prefer adding a registered subclass or function over adding `if/elif` dispatch.
- Commit messages use gitmoji prefixes (e.g. `🐛`, `✨`, `♻️`, `🎨`, `⚡`).
- The 256×256 feature shape is required by the ONNX models. Do not change it.
- Tests compare featurizer output to reference data in `tests/data/test.h5` (features) and `tests/data/test.highres.h5` (raw slice). Any change to the slicing, downsampling or normalisation maths must keep `test_featurize` passing, or the reference must be regenerated deliberately. To regenerate `test.h5`, build the candy exactly as `test_featurize` does (same `Slice`, `wbin`, `dm`, `snr` and `t0`), run `Featurizer["CPU"]`, and call `candy.save(fn="tests/data/test.h5")`. Diff it against the old file before committing. The DMT is sensitive to the shift arithmetic, because `allshifts` truncates float shifts to integers. Keep `perdmshifts`/`allshifts` in float64 using only `+ - * /` (no `**`), so the results are the same on every CPU. `znorm` is a numba kernel compiled without fastmath, with sequential sums in float64, for the same reason: scipy's `detrend` (LAPACK) and numpy's SIMD reductions round differently on different CPUs. Do not reintroduce them, and keep `gpustarts` free of fastmath. To check a change, run the test with `OPENBLAS_CORETYPE` set to e.g. `Haswell`, `Zen` or `Prescott`.

## Known pitfalls

- Never create a `src/candies/app.py` module next to the `src/candies/app/` package. A package normally takes precedence over a module of the same name, so this would break the `candies` CLI only if `app/__init__.py` were ever removed. It would still confuse readers and tools.
- Channel 0 is always the highest frequency. SIGPROC files with `foff >= 0` are refused (`base.checkfoff`), as SIGPROC's own `dedisperse` does; raw GMRT files that start at the lowest frequency are flipped (as a view) in `GMRTFile.slice`.
- The number of channels must be a multiple of 256. `Featurizer` raises a `CandiesError` otherwise.
