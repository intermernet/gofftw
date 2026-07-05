package fft

import "math"

// Real-input transforms. Conventions match FFTW:
//   - R2CPlan (forward) maps n reals to n/2+1 complex values (the
//     non-redundant half of the Hermitian-symmetric spectrum).
//   - C2RPlan (backward) maps n/2+1 complex values to n reals,
//     unnormalized: C2R(R2C(x)) == n*x.
//
// For even n the transform is computed with a complex FFT of size n/2 by
// packing adjacent real pairs into complex values; for odd n a full-size
// complex FFT is used.

// R2CPlan is a plan for a 1-D real-to-complex (forward) transform.
type R2CPlan struct {
	n    int
	half *Plan        // even n: complex plan of size n/2
	full *Plan        // odd n: complex plan of size n
	tw   []complex128 // even n: exp(-2*pi*i*k/n), k in [0, n/2]
	buf  []complex128
	buf2 []complex128
}

// NewR2CPlan creates a plan transforming n real values into n/2+1 complex
// values. It panics if n < 1.
func NewR2CPlan(n int) *R2CPlan {
	if n < 1 {
		panic("fft: transform size must be >= 1")
	}
	p := &R2CPlan{n: n}
	if n == 1 {
		return p
	}
	if n%2 == 0 {
		h := n / 2
		p.half = NewPlan(h, Forward)
		p.tw = make([]complex128, h+1)
		for k := 0; k <= h; k++ {
			p.tw[k] = cis(-2 * math.Pi * float64(k) / float64(n))
		}
		p.buf = make([]complex128, h)
		p.buf2 = make([]complex128, h)
	} else {
		p.full = NewPlan(n, Forward)
		p.buf = make([]complex128, n)
		p.buf2 = make([]complex128, n)
	}
	return p
}

// Len returns the real input length n; the complex output length is n/2+1.
func (p *R2CPlan) Len() int { return p.n }

// Execute transforms src[:n] into dst[:n/2+1]. dst and src must not overlap.
func (p *R2CPlan) Execute(dst []complex128, src []float64) {
	n := p.n
	if len(src) < n || len(dst) < n/2+1 {
		panic("fft: slice shorter than plan size")
	}
	if n == 1 {
		dst[0] = complex(src[0], 0)
		return
	}
	if p.full != nil {
		for j := 0; j < n; j++ {
			p.buf[j] = complex(src[j], 0)
		}
		p.full.Execute(p.buf2, p.buf)
		copy(dst[:n/2+1], p.buf2)
		return
	}
	h := n / 2
	for j := 0; j < h; j++ {
		p.buf[j] = complex(src[2*j], src[2*j+1])
	}
	p.half.Execute(p.buf2, p.buf)
	z := p.buf2
	// X[k] = (Z[k] + conj(Z[h-k]))/2 - i*tw[k]*(Z[k] - conj(Z[h-k]))/2,
	// with indices mod h (Z[h] == Z[0]).
	for k := 0; k <= h; k++ {
		zk := z[k%h]
		znk := z[(h-k)%h]
		a := zk + complex(real(znk), -imag(znk))
		bd := zk - complex(real(znk), -imag(znk))
		u := p.tw[k] * bd
		dst[k] = complex(0.5*(real(a)+imag(u)), 0.5*(imag(a)-real(u)))
	}
}

// C2RPlan is a plan for a 1-D complex-to-real (backward) transform.
type C2RPlan struct {
	n    int
	half *Plan
	full *Plan
	tw   []complex128 // even n: exp(+2*pi*i*k/n), k in [0, n/2)
	buf  []complex128
	buf2 []complex128
}

// NewC2RPlan creates a plan transforming n/2+1 complex values (a Hermitian
// half-spectrum) into n real values, scaled by n like FFTW's c2r transform.
// It panics if n < 1.
func NewC2RPlan(n int) *C2RPlan {
	if n < 1 {
		panic("fft: transform size must be >= 1")
	}
	p := &C2RPlan{n: n}
	if n == 1 {
		return p
	}
	if n%2 == 0 {
		h := n / 2
		p.half = NewPlan(h, Backward)
		p.tw = make([]complex128, h)
		for k := 0; k < h; k++ {
			p.tw[k] = cis(2 * math.Pi * float64(k) / float64(n))
		}
		p.buf = make([]complex128, h)
		p.buf2 = make([]complex128, h)
	} else {
		p.full = NewPlan(n, Backward)
		p.buf = make([]complex128, n)
		p.buf2 = make([]complex128, n)
	}
	return p
}

// Len returns the real output length n; the complex input length is n/2+1.
func (p *C2RPlan) Len() int { return p.n }

// Execute transforms src[:n/2+1] into dst[:n]. The imaginary parts of src[0]
// (and src[n/2] for even n) are assumed to be zero, as produced by R2CPlan.
// dst and src must not overlap; src is not modified.
func (p *C2RPlan) Execute(dst []float64, src []complex128) {
	n := p.n
	if len(dst) < n || len(src) < n/2+1 {
		panic("fft: slice shorter than plan size")
	}
	if n == 1 {
		dst[0] = real(src[0])
		return
	}
	if p.full != nil {
		p.buf[0] = src[0]
		for k := 1; k <= n/2; k++ {
			p.buf[k] = src[k]
			p.buf[n-k] = complex(real(src[k]), -imag(src[k]))
		}
		p.full.Execute(p.buf2, p.buf)
		for j := 0; j < n; j++ {
			dst[j] = real(p.buf2[j])
		}
		return
	}
	h := n / 2
	// Z[k] = (X[k] + conj(X[h-k])) + i*tw[k]*(X[k] - conj(X[h-k])), where
	// tw[k] = exp(+2*pi*i*k/n) is the conjugate of the forward twiddle; the
	// missing factor 1/2 makes the final output n-scaled.
	for k := 0; k < h; k++ {
		xk := src[k]
		xnk := src[h-k]
		xnkc := complex(real(xnk), -imag(xnk))
		a := xk + xnkc
		bd := xk - xnkc
		u := p.tw[k] * bd
		p.buf[k] = complex(real(a)-imag(u), imag(a)+real(u))
	}
	p.half.Execute(p.buf2, p.buf)
	for j := 0; j < h; j++ {
		dst[2*j] = real(p.buf2[j])
		dst[2*j+1] = imag(p.buf2[j])
	}
}
