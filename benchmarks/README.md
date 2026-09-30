# gofftw vs FFTW3 benchmarks

Compares this library against the original C [FFTW3](https://www.fftw.org/)
library, using an identical hand-rolled timing harness in both languages so
the two are measured the same way rather than each using its own
benchmarking idiom.

## Layout

```
benchmarks/
  main.go       the runner: builds and runs everything below, writes results/report.md
  go/           standalone Go benchmark harness (imports github.com/intermernet/gofftw/fft)
  c/            standalone C benchmark harness (links against FFTW3)
  results/      generated: binaries, raw per-variant CSV, report.md (gitignored)
```

## Running

```sh
go run ./benchmarks
```

This is the whole script, and it's the same command on Linux, macOS, and
Windows — Go is already a dependency of this repo and needs no separate
`.sh`/`.ps1` wrapper to be cross-platform. It builds the Go harness (twice,
once scalar and once with `GOEXPERIMENT=simd` if the toolchain is Go 1.27+
on amd64), builds the C harness against whatever FFTW3 installation it can
find, runs all of them with an identical size/iteration schedule, and
writes `benchmarks/results/report.md` plus one raw CSV per variant.

Optional flags: `-warmup=N` (default 3) and `-mintime-ms=N` (default 300),
passed through to every variant.

Any variant that can't be built on the current machine is skipped with a
clear diagnostic in both the terminal output and the report's "Skipped
variants" section — the script doesn't hard-fail just because, say, FFTW3
isn't installed; it reports what it could.

### Requirements

- Go 1.21+ (Go 1.27+ on amd64 to also get the SIMD column)
- A C compiler (`cc`, `gcc`, or `clang`) and FFTW3 (headers + library):
  - Debian/Ubuntu: `sudo apt install build-essential libfftw3-dev`
  - macOS: `brew install fftw` (Xcode command line tools for `clang`)
  - Windows (MSYS2): `pacman -S mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-fftw`,
    then run from an MSYS2/UCRT64 shell (or otherwise ensure that `gcc` and
    FFTW3 are on `PATH`)
  - vcpkg: `vcpkg install fftw3`

If no C compiler or no FFTW3 is found, the runner tries several linking
strategies (static and dynamic, a few common install prefixes) before
giving up and skipping the C variant — see `buildC` in `main.go` for the
exact list if a particular setup still isn't found.

## What's actually being compared, and what isn't

Read `report.md`'s own "Methodology and caveats" section (regenerated each
run) for the full list, but the short version:

- FFTW is run with `FFTW_ESTIMATE` (heuristic planning, no runtime
  measurement), matching gofftw's own no-"wisdom" design. This is a
  deliberate fairness choice — `FFTW_MEASURE`/`FFTW_PATIENT` would buy FFTW
  faster execution at the cost of much slower plan creation, which is a
  different tradeoff than what's being compared here.
- Both sides run single-threaded. gofftw auto-parallelizes 1-D transforms
  ≥2¹⁷ and all 2-D/N-D transforms across `GOMAXPROCS`; FFTW here isn't
  linked against `fftw3_threads`/`fftw3_omp`. This isolates per-core
  algorithm/codegen efficiency, at the cost of understating gofftw's
  real-world throughput on large transforms.
- The FFTW3 build in use has its own internal vectorized codelets (see the
  version string in the report). This is each library's normal,
  best-available codepath, not a scalar-vs-SIMD test.
- Sizes and categories (`pow2`/`mixed`/`prime`) match `fft/bench_test.go`'s
  `BenchmarkC2C`, so these results are directly comparable to the numbers
  already in the top-level README.
- It's a single machine, single run. Wall-clock timing is thermally and
  scheduler sensitive, especially on laptops — re-run for confidence, and
  treat small differences (under ~15%) as noise.

## Methodology

Both harnesses (`go/main.go`, `c/bench.c`) do exactly the same thing for
each size: generate identical input data, time one plan creation (as a
time-boxed loop of repeated creations, to get a stable reading even for
sizes where a single creation is too fast to measure reliably), run
`warmup` untimed executions on fixed in/out buffers, then run timed
executions until at least `mintime-ms` has elapsed, reporting nanoseconds
per execution and throughput in MB/s (`size * 16 bytes * iterations /
elapsed`, matching `b.SetBytes` in `fft/bench_test.go`).

The runner (`main.go`) passes the identical size list to every variant as
command-line arguments — there's one source of truth for what's being
benchmarked (the `sizes` slice in `main.go`), not three copies that could
drift apart.
