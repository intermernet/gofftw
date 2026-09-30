# gofftw

A pure Go FFT library modeled on [FFTW3](https://www.fftw.org/)'s
planner/execute API. No cgo, no assembly, no dependencies outside the
standard library — it compiles and runs identically on Windows, Linux, and
macOS, on any architecture Go supports.

> **Note:** this is an independent implementation of the classical FFT
> algorithms (mixed-radix Cooley–Tukey, Bluestein's chirp-z) written from the
> published literature. It is **not** a translation of FFTW's GPL source
> code, which is why it can be MIT licensed. "FFTW" is used here only to
> describe the API style and conventions.

## Features

- **Complex-to-complex 1-D transforms of any size** `n ≥ 1`.
  Sizes factorable into {2, 3, 4, 5, …, 31} use iterative mixed-radix
  Cooley–Tukey with hard-coded radix-2/3/4/5 kernels; sizes with larger prime
  factors fall back to Bluestein's algorithm (still O(n log n)).
- **Real-input transforms** (`R2CPlan`, `C2RPlan`) using the half-size
  complex-packing trick for even n.
- **Multi-dimensional transforms** (`PlanND`) via row–column decomposition,
  automatically parallelized across `GOMAXPROCS` goroutines for large arrays.
- **Cache-friendly large transforms:** 1-D sizes ≥ 2¹⁷ use Bailey's
  four-step algorithm — the transform is computed as an n₁×n₂ matrix
  transform (blocked column FFTs fused with the twiddle multiply, contiguous
  row FFTs, blocked transpose) so every pass works in cache-sized tiles, and
  all passes run parallel across `GOMAXPROCS` goroutines.
- **Experimental SIMD codelets** (amd64, Go 1.27+): built with
  `GOEXPERIMENT=simd`, the radix-2/3/4/5 kernels and pointwise complex
  multiplies use AVX+FMA vector code via the experimental `simd/archsimd`
  package, processing two `complex128` per 256-bit vector (~1.4–2× faster).
  The scalar kernels remain the fallback at runtime on CPUs without AVX/FMA
  and at build time everywhere else, so the package works unchanged on all
  platforms. Go 1.27 also added a portable `simd` package, but its vector
  type has no lane-shuffle or fused multiply-add-subtract operations — only
  uniform elementwise ops — so it can't express the interleaved-complex128
  tricks these kernels rely on; `archsimd` remains the implementation here.
  Go 1.27 also revised `archsimd`'s amd64 API (breaking change from 1.26) and
  added arm64/wasm support, which `simd_amd64.go` doesn't use yet — the
  kernels are still amd64/AVX-specific (see "Differences from FFTW" below).
- **FFTW conventions:** `Forward` is the negative-exponent transform,
  transforms are unnormalized (`Backward(Forward(x)) == n·x`,
  `C2R(R2C(x)) == n·x`), and plans are created once and executed many times
  with **zero allocation per execution**.

## Usage

```go
import "github.com/intermernet/gofftw/fft"

// One-shot convenience (allocates; IFFT is 1/n-normalized):
y := fft.FFT(x)
x2 := fft.IFFT(y) // x2 == x

// Plan-based (fast path — reuse the plan, no allocation per call):
p := fft.NewPlan(1024, fft.Forward)
p.Execute(dst, src) // dst and src may be the same slice (in-place)

// Real input: n reals -> n/2+1 complex (Hermitian half-spectrum)
rp := fft.NewR2CPlan(n)
rp.Execute(spectrum, samples)
cp := fft.NewC2RPlan(n)
cp.Execute(samples2, spectrum) // == n * samples

// 2-D / N-D (row-major, last dimension contiguous):
p2 := fft.NewPlan2(rows, cols, fft.Forward)
p2.Execute(img, img)
```

A `Plan` is not safe for concurrent use; call `Clone()` to get an independent
plan that shares the precomputed twiddle tables.

## Design

- **Planning** factors n (preferring radix 4), builds the mixed-radix
  digit-reversal permutation and per-stage twiddle tables once.
- **Execution** is a single gather pass followed by in-place iterative
  decimation-in-time stages. Kernels are written so the Go compiler can
  eliminate bounds checks in the inner loops.
- **Bluestein** sizes precompute the chirp and the FFT of the convolution
  kernel at plan time; execution is two power-of-two FFTs plus a pointwise
  multiply.

## Performance

Representative numbers on an i7-11370H (1-D sizes below 2¹⁷ are
single-threaded; larger 1-D and 2-D transforms parallelize automatically):

| Transform            | scalar    | GOEXPERIMENT=simd (Go 1.27+) |
|----------------------|-----------|-------------------|
| c2c 1024 (2¹⁰)       | ~8.4 µs   | ~6.0 µs           |
| c2c 65536            | ~1.0 ms   | ~0.65 ms          |
| c2c 2²⁰ (four-step)  | ~10 ms    | ~8.5 ms           |
| c2c 100000 (2⁵·5⁵)   | ~3.2 ms   | ~1.6 ms           |
| c2c 1021 (prime)     | ~90 µs    | ~50 µs            |
| 2-D 512×512          | ~1.7 ms   | —                 |

Before the four-step path, c2c 2²⁰ took ~40 ms — the blocked matrix
decomposition is a 4–5× win at large sizes. Run
`go test ./fft/ -bench .` (optionally with `GOEXPERIMENT=simd` on amd64,
Go 1.27+)
to measure on your machine.

## Differences from FFTW

- No runtime measurement planner ("wisdom") — planning is heuristic and fast.
- SIMD is opt-in and experimental (Go 1.27+, `GOEXPERIMENT=simd`, amd64
  only for now — `archsimd` itself gained arm64/wasm support in Go 1.27, but
  these kernels don't target them yet); default builds are pure scalar Go.
- Transform types: c2c (1-D and N-D), r2c/c2r (1-D). FFTW's r2r transforms
  (DCT/DST), guru interface, and distributed-memory transforms are not
  implemented.
- Double precision (`complex128`/`float64`) only.

## License

MIT — see [LICENSE](LICENSE).
