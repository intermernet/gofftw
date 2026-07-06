package fft

import "math"

// bluestein implements the chirp-z transform: an arbitrary-size DFT expressed
// as a circular convolution of length m (a power of two >= 2n-1), which is
// evaluated with power-of-two FFTs. Used when n has a prime factor > maxRadix.
type bluestein struct {
	n, m int
	w    []complex128 // chirp: w[k] = exp(dir*i*pi*k^2/n), len n
	fb   []complex128 // forward FFT of the convolution kernel, len m
	fwd  *Plan        // power-of-two plans, always executed out-of-place
	inv  *Plan
	buf  []complex128
	buf2 []complex128
}

func newBluestein(n int, dir Direction) *bluestein {
	m := 1
	for m < 2*n-1 {
		m <<= 1
	}
	b := &bluestein{
		n:    n,
		m:    m,
		w:    make([]complex128, n),
		fwd:  NewPlan(m, Forward),
		inv:  NewPlan(m, Backward),
		buf:  make([]complex128, m),
		buf2: make([]complex128, m),
	}
	sign := float64(dir)
	twoN := int64(2 * n)
	for k := 0; k < n; k++ {
		// k^2 mod 2n keeps the argument small: exp(i*pi*k^2/n) has period
		// 2n in k^2. n < 2^31 so k*k fits in int64.
		kk := (int64(k) * int64(k)) % twoN
		b.w[k] = cis(sign * math.Pi * float64(kk) / float64(n))
	}
	// Kernel: conj(w[|j|]) wrapped circularly into length m.
	kernel := make([]complex128, m)
	for k := 0; k < n; k++ {
		c := complex(real(b.w[k]), -imag(b.w[k]))
		kernel[k] = c
		if k > 0 {
			kernel[m-k] = c
		}
	}
	b.fb = make([]complex128, m)
	b.fwd.Execute(b.fb, kernel)
	return b
}

func (b *bluestein) execute(dst, src []complex128) {
	n, m := b.n, b.m
	for k := 0; k < n; k++ {
		b.buf[k] = src[k] * b.w[k]
	}
	for k := n; k < m; k++ {
		b.buf[k] = 0
	}
	b.fwd.Execute(b.buf2, b.buf)
	cmulv(b.buf2, b.buf2, b.fb)
	b.inv.Execute(b.buf, b.buf2)
	invM := 1 / float64(m)
	for k := 0; k < n; k++ {
		z := b.buf[k] * b.w[k]
		dst[k] = complex(real(z)*invM, imag(z)*invM)
	}
}

// clone shares the immutable chirp and kernel tables but gets private
// convolution buffers and sub-plans (large power-of-two plans use the
// four-step path, which has per-plan mutable state).
func (b *bluestein) clone() *bluestein {
	c := *b
	c.fwd = b.fwd.Clone()
	c.inv = b.inv.Clone()
	c.buf = make([]complex128, b.m)
	c.buf2 = make([]complex128, b.m)
	return &c
}
