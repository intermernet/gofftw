package fft

import "math"

// Plan holds everything precomputed for a complex-to-complex transform of a
// fixed size and direction: the input permutation (mixed-radix digit
// reversal), per-stage twiddle-factor tables, and scratch space so that
// Execute performs no allocation.
type Plan struct {
	n       int
	dir     Direction
	perm    []int32
	stages  []stage
	scratch []complex128 // in-place staging; intermediate matrix for four-step
	blue    *bluestein   // non-nil when n has a prime factor > maxRadix
	four    *fourStep    // non-nil when n >= fourStepMin (cache-friendly path)
}

// stage is one pass of the iterative decimation-in-time algorithm: it
// combines groups of radix sub-transforms of length m into transforms of
// length radix*m.
type stage struct {
	radix int
	m     int
	// tw[(q-1)*m+j] = W^(j*q) with W = exp(dir*2*pi*i/(radix*m)), for j in
	// [0,m), q in [1,radix). Planar layout (one contiguous plane per q) so
	// SIMD kernels can load twiddles for adjacent j with one vector load.
	tw []complex128
	// wr[k] = exp(dir*2*pi*i*k/radix); used only by the generic butterfly.
	wr []complex128
}

// NewPlan creates a plan for a 1-D complex-to-complex transform of size n in
// the given direction. It panics if n < 1.
func NewPlan(n int, dir Direction) *Plan {
	if n < 1 {
		panic("fft: transform size must be >= 1")
	}
	p := &Plan{n: n, dir: dir}
	factors, needBluestein := factorize(n)
	if needBluestein {
		p.blue = newBluestein(n, dir)
		return p
	}
	if n >= fourStepMin && len(factors) >= 2 {
		p.four = newFourStep(n, factors, dir)
		p.scratch = make([]complex128, n)
		return p
	}
	p.perm = makePerm(n, factors)
	sign := float64(dir)
	m := 1
	// Stages run in reverse factor order: the recursion peels factors[0]
	// first, so its combine step happens last.
	for i := len(factors) - 1; i >= 0; i-- {
		r := factors[i]
		l := r * m
		st := stage{radix: r, m: m, tw: make([]complex128, (r-1)*m)}
		for q := 1; q < r; q++ {
			plane := st.tw[(q-1)*m : q*m]
			for j := 0; j < m; j++ {
				plane[j] = cis(sign * 2 * math.Pi * float64(j*q) / float64(l))
			}
		}
		if r > 5 {
			st.wr = make([]complex128, r)
			for k := 0; k < r; k++ {
				st.wr[k] = cis(sign * 2 * math.Pi * float64(k) / float64(r))
			}
		}
		p.stages = append(p.stages, st)
		m = l
	}
	p.scratch = make([]complex128, n)
	return p
}

// makePerm builds the mixed-radix digit-reversal permutation for the given
// factor order: output slot i takes input element perm[i].
func makePerm(n int, factors []int) []int32 {
	perm := make([]int32, n)
	var rec func(off, base, stride, sub int, f []int)
	rec = func(off, base, stride, sub int, f []int) {
		if len(f) == 0 {
			perm[off] = int32(base)
			return
		}
		r := f[0]
		m := sub / r
		for q := 0; q < r; q++ {
			rec(off+q*m, base+q*stride, stride*r, m, f[1:])
		}
	}
	rec(0, 0, 1, n, factors)
	return perm
}

// Len returns the transform size.
func (p *Plan) Len() int { return p.n }

// Direction returns the transform direction.
func (p *Plan) Direction() Direction { return p.dir }

// Execute computes the transform of src[:n] into dst[:n]. dst and src may be
// the same slice (in-place); otherwise they must not overlap. The transform
// is unnormalized. Execute performs no allocation and does not modify src
// (unless dst aliases it).
func (p *Plan) Execute(dst, src []complex128) {
	n := p.n
	if len(dst) < n || len(src) < n {
		panic("fft: slice shorter than plan size")
	}
	if p.blue != nil {
		p.blue.execute(dst, src)
		return
	}
	if p.four != nil {
		// In-place is safe: src is only read in the column pass, dst only
		// written in the final transpose.
		p.four.execute(dst[:n], src[:n], p.scratch)
		return
	}
	if &dst[0] == &src[0] {
		copy(p.scratch, src[:n])
		src = p.scratch
	}
	for i, pi := range p.perm {
		dst[i] = src[pi]
	}
	sign := float64(p.dir)
	for i := range p.stages {
		p.stages[i].apply(dst[:n], n, sign)
	}
}

// Clone returns an independent plan that shares the immutable precomputed
// tables with p but has its own buffers, so the two can be executed
// concurrently.
func (p *Plan) Clone() *Plan {
	q := *p
	if p.scratch != nil {
		q.scratch = make([]complex128, len(p.scratch))
	}
	if p.blue != nil {
		q.blue = p.blue.clone()
	}
	if p.four != nil {
		q.four = p.four.clone()
	}
	return &q
}
