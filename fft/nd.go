package fft

import (
	"runtime"
	"sync"
)

// parallelMin is the number of elements on an axis pass below which the
// transform runs single-threaded (goroutine overhead would dominate).
const parallelMin = 1 << 14

// PlanND is a plan for a multi-dimensional complex-to-complex transform of a
// row-major array, computed by transforming each axis in turn (row-column
// decomposition). Large transforms are parallelized across GOMAXPROCS
// goroutines. Like Plan, execution is unnormalized and a PlanND is not safe
// for concurrent use.
type PlanND struct {
	dims    []int
	total   int
	dir     Direction
	workers []*ndWorker
}

// ndWorker holds per-goroutine state: one 1-D plan per distinct axis length
// plus gather/scatter buffers for strided axes.
type ndWorker struct {
	plans map[int]*Plan
	buf   []complex128
	buf2  []complex128
}

// NewPlanND creates a plan for a transform over a row-major array with the
// given dimensions (dims[len(dims)-1] is the contiguous axis, as in FFTW).
// It panics if dims is empty or any dimension is < 1.
func NewPlanND(dims []int, dir Direction) *PlanND {
	if len(dims) == 0 {
		panic("fft: no dimensions")
	}
	total := 1
	maxDim := 1
	for _, d := range dims {
		if d < 1 {
			panic("fft: transform size must be >= 1")
		}
		total *= d
		if d > maxDim {
			maxDim = d
		}
	}
	p := &PlanND{dims: append([]int(nil), dims...), total: total, dir: dir}
	base := &ndWorker{
		plans: make(map[int]*Plan),
		buf:   make([]complex128, maxDim),
		buf2:  make([]complex128, maxDim),
	}
	for _, d := range dims {
		if d > 1 && base.plans[d] == nil {
			base.plans[d] = NewPlan(d, dir)
		}
	}
	p.workers = []*ndWorker{base}
	if nw := runtime.GOMAXPROCS(0); nw > 1 && total >= parallelMin {
		for i := 1; i < nw; i++ {
			w := &ndWorker{
				plans: make(map[int]*Plan, len(base.plans)),
				buf:   make([]complex128, maxDim),
				buf2:  make([]complex128, maxDim),
			}
			for d, pl := range base.plans {
				w.plans[d] = pl.Clone()
			}
			p.workers = append(p.workers, w)
		}
	}
	return p
}

// NewPlan2 creates a plan for an n0 x n1 transform (n1 contiguous).
func NewPlan2(n0, n1 int, dir Direction) *PlanND {
	return NewPlanND([]int{n0, n1}, dir)
}

// Dims returns the transform dimensions.
func (p *PlanND) Dims() []int { return append([]int(nil), p.dims...) }

// Len returns the total number of elements.
func (p *PlanND) Len() int { return p.total }

// Execute computes the transform of src into dst, both row-major of length
// Len(). dst and src may be the same slice; otherwise they must not overlap.
func (p *PlanND) Execute(dst, src []complex128) {
	if len(dst) < p.total || len(src) < p.total {
		panic("fft: slice shorter than plan size")
	}
	if &dst[0] != &src[0] {
		copy(dst[:p.total], src[:p.total])
	}
	data := dst[:p.total]
	stride := 1
	for a := len(p.dims) - 1; a >= 0; a-- {
		n := p.dims[a]
		if n > 1 {
			p.transformAxis(data, n, stride)
		}
		stride *= n
	}
}

func (p *PlanND) transformAxis(data []complex128, n, stride int) {
	nlines := p.total / n
	nw := len(p.workers)
	if nw > nlines {
		nw = nlines
	}
	if p.total < parallelMin {
		nw = 1
	}
	if nw == 1 {
		p.workers[0].doLines(data, n, stride, 0, nlines)
		return
	}
	chunk := (nlines + nw - 1) / nw
	var wg sync.WaitGroup
	for i := 0; i < nw; i++ {
		lo := i * chunk
		hi := lo + chunk
		if hi > nlines {
			hi = nlines
		}
		if lo >= hi {
			break
		}
		wg.Add(1)
		go func(w *ndWorker, lo, hi int) {
			defer wg.Done()
			w.doLines(data, n, stride, lo, hi)
		}(p.workers[i], lo, hi)
	}
	wg.Wait()
}

// doLines transforms lines [lo, hi) along an axis of length n with the given
// element stride. Line l starts at (l/stride)*n*stride + l%stride.
func (w *ndWorker) doLines(data []complex128, n, stride, lo, hi int) {
	pl := w.plans[n]
	if stride == 1 {
		for l := lo; l < hi; l++ {
			row := data[l*n : (l+1)*n]
			pl.Execute(row, row)
		}
		return
	}
	buf, buf2 := w.buf[:n], w.buf2[:n]
	for l := lo; l < hi; l++ {
		base := (l/stride)*n*stride + l%stride
		for t := 0; t < n; t++ {
			buf[t] = data[base+t*stride]
		}
		pl.Execute(buf2, buf)
		for t := 0; t < n; t++ {
			data[base+t*stride] = buf2[t]
		}
	}
}
