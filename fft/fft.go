// Package fft provides fast Fourier transforms in pure Go, modeled on the
// FFTW3 planner/execute API.
//
// Like FFTW, transforms are unnormalized: executing a Forward transform
// followed by a Backward transform multiplies the input by n. The
// convenience function IFFT divides by n; plan-based execution does not.
//
// A Plan is created once for a given size and direction and may be executed
// many times on different data with no allocation. Plans are not safe for
// concurrent use by multiple goroutines; use Clone to obtain an independent
// plan sharing the (immutable) precomputed tables.
//
// Supported transforms:
//   - complex-to-complex, any size n >= 1 (mixed-radix Cooley-Tukey with
//     codelets for radix 2/3/4/5, generic small-prime butterflies, and
//     Bluestein's algorithm for sizes with prime factors > 31)
//   - real-to-complex and complex-to-real (R2CPlan, C2RPlan)
//   - multi-dimensional complex transforms (PlanND), parallelized across
//     goroutines for large problems
package fft

import "math"

// Direction is the sign of the exponent in the transform, following FFTW's
// convention: Forward is exp(-2*pi*i*jk/n), Backward is exp(+2*pi*i*jk/n).
type Direction int

const (
	Forward  Direction = -1
	Backward Direction = 1
)

// cis returns exp(i*theta).
func cis(theta float64) complex128 {
	s, c := math.Sincos(theta)
	return complex(c, s)
}

// FFT computes the forward discrete Fourier transform of x, returning a new
// slice. For repeated transforms of the same size, create a Plan instead.
func FFT(x []complex128) []complex128 {
	y := make([]complex128, len(x))
	if len(x) == 0 {
		return y
	}
	NewPlan(len(x), Forward).Execute(y, x)
	return y
}

// IFFT computes the inverse discrete Fourier transform of x, normalized by
// 1/n so that IFFT(FFT(x)) == x. For repeated transforms of the same size,
// create a Plan with Backward direction instead (note: plan execution is
// unnormalized, matching FFTW).
func IFFT(x []complex128) []complex128 {
	y := make([]complex128, len(x))
	if len(x) == 0 {
		return y
	}
	NewPlan(len(x), Backward).Execute(y, x)
	s := 1 / float64(len(x))
	for i := range y {
		y[i] = complex(real(y[i])*s, imag(y[i])*s)
	}
	return y
}
