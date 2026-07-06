package fft

import (
	"math"
	"math/bits"
	"runtime"
	"sort"
	"sync"
)

// fourStepMin is the size at or above which 1-D transforms use the
// cache-friendly four-step (Bailey) algorithm. Variable so tests can force
// either path.
var fourStepMin = 1 << 17

// fourStepColBlock is the number of matrix columns gathered per pass in the
// column-FFT step; the gather buffer is fourStepColBlock*n1 elements and
// should fit comfortably in L2.
const fourStepColBlock = 16

// fourStep computes a size-n DFT as an n1 x n2 matrix transform (Bailey's
// four-step algorithm), decomposing j = j1*n2 + j2, k = k1 + n1*k2:
//
//	X[k1 + n1*k2] = sum_j2 W_n^(j2*k1) * W_n2^(j2*k2) *
//	                [ sum_j1 W_n1^(j1*k1) * x[j1*n2 + j2] ]
//
// Step 1: FFT each column (length n1, gathered in cache-friendly blocks).
// Step 2: multiply by twiddles W_n^(j2*k1) (fused into step 1's blocks).
// Step 3: FFT each row (length n2, contiguous).
// Step 4: transpose the n1 x n2 result into dst.
//
// Every touch of main memory is either contiguous or a blocked transpose, so
// the working set per pass fits in cache. All steps run parallel across
// workers.
type fourStep struct {
	n, n1, n2 int
	// Two-level twiddle factorization: W_n^t = coarse[t>>fineBits] *
	// fine[t&fineMask], using O(sqrt n) memory instead of an n-entry table.
	coarse, fine []complex128
	fineBits     uint
	fineMask     int
	workers      []*fsWorker
}

type fsWorker struct {
	colPlan *Plan        // size n1
	rowPlan *Plan        // size n2
	gbuf    []complex128 // column-major gather block, fourStepColBlock*n1
	tbuf    []complex128 // per-column twiddles, n1
}

// splitFactors partitions the radix list into two balanced products n1 <= n2.
func splitFactors(n int, factors []int) (n1, n2 int) {
	f := append([]int(nil), factors...)
	sort.Sort(sort.Reverse(sort.IntSlice(f)))
	n1, n2 = 1, 1
	for _, r := range f {
		if n1 < n2 {
			n1 *= r
		} else {
			n2 *= r
		}
	}
	if n1 > n2 {
		n1, n2 = n2, n1
	}
	return n1, n2
}

func newFourStep(n int, factors []int, dir Direction) *fourStep {
	f := &fourStep{n: n}
	f.n1, f.n2 = splitFactors(n, factors)
	sign := float64(dir)

	// ceil(log2 n) split in half: fine table >= sqrt(n) entries.
	l := bits.Len(uint(n - 1))
	f.fineBits = uint((l + 1) / 2)
	f.fineMask = 1<<f.fineBits - 1
	f.fine = make([]complex128, 1<<f.fineBits)
	for i := range f.fine {
		f.fine[i] = cis(sign * 2 * math.Pi * float64(i) / float64(n))
	}
	f.coarse = make([]complex128, ((n-1)>>f.fineBits)+1)
	for c := range f.coarse {
		f.coarse[c] = cis(sign * 2 * math.Pi * float64(c<<f.fineBits) / float64(n))
	}

	colPlan := NewPlan(f.n1, dir)
	rowPlan := NewPlan(f.n2, dir)
	nw := runtime.GOMAXPROCS(0)
	if nw < 1 {
		nw = 1
	}
	f.workers = make([]*fsWorker, nw)
	for i := range f.workers {
		w := &fsWorker{
			gbuf: make([]complex128, fourStepColBlock*f.n1),
			tbuf: make([]complex128, f.n1),
		}
		if i == 0 {
			w.colPlan, w.rowPlan = colPlan, rowPlan
		} else {
			w.colPlan, w.rowPlan = colPlan.Clone(), rowPlan.Clone()
		}
		f.workers[i] = w
	}
	return f
}

// tw returns W_n^t for 0 <= t < n.
func (f *fourStep) tw(t int) complex128 {
	return f.coarse[t>>f.fineBits] * f.fine[t&f.fineMask]
}

// parallel runs fn over [0, nitems) chunks, one worker per goroutine.
func (f *fourStep) parallel(nitems int, fn func(w *fsWorker, lo, hi int)) {
	nw := len(f.workers)
	if nw > nitems {
		nw = nitems
	}
	if nw <= 1 {
		fn(f.workers[0], 0, nitems)
		return
	}
	chunk := (nitems + nw - 1) / nw
	var wg sync.WaitGroup
	for i := 0; i < nw; i++ {
		lo := i * chunk
		hi := min(lo+chunk, nitems)
		if lo >= hi {
			break
		}
		wg.Add(1)
		go func(w *fsWorker, lo, hi int) {
			defer wg.Done()
			fn(w, lo, hi)
		}(f.workers[i], lo, hi)
	}
	wg.Wait()
}

// execute transforms src into dst using scratch (all length n, plan-owned
// scratch). dst may alias src: src is only read in the column pass and dst is
// only written in the final transpose.
func (f *fourStep) execute(dst, src, scratch []complex128) {
	// Steps 1+2: column FFTs and twiddles, blocked over columns.
	nblocks := (f.n2 + fourStepColBlock - 1) / fourStepColBlock
	f.parallel(nblocks, func(w *fsWorker, lo, hi int) {
		for b := lo; b < hi; b++ {
			c0 := b * fourStepColBlock
			c1 := min(c0+fourStepColBlock, f.n2)
			f.colPass(w, src, scratch, c0, c1)
		}
	})
	// Step 3: contiguous row FFTs on the n1 x n2 intermediate.
	f.parallel(f.n1, func(w *fsWorker, lo, hi int) {
		for k1 := lo; k1 < hi; k1++ {
			row := scratch[k1*f.n2 : (k1+1)*f.n2]
			w.rowPlan.Execute(row, row)
		}
	})
	// Step 4: transpose n1 x n2 -> n2 x n1 into dst.
	f.parallel(f.n2, func(_ *fsWorker, lo, hi int) {
		transposeInto(dst, scratch, f.n1, f.n2, lo, hi)
	})
}

// colPass gathers columns [c0,c1) of the n1 x n2 matrix src into a compact
// column-major block, FFTs each column, applies the four-step twiddles, and
// scatters the block into scratch (same n1 x n2 layout).
func (f *fourStep) colPass(w *fsWorker, src, scratch []complex128, c0, c1 int) {
	n1, n2 := f.n1, f.n2
	cw := c1 - c0
	g := w.gbuf
	for j1 := 0; j1 < n1; j1++ {
		row := src[j1*n2+c0 : j1*n2+c1]
		for jj, v := range row {
			g[jj*n1+j1] = v
		}
	}
	for jj := 0; jj < cw; jj++ {
		col := g[jj*n1 : (jj+1)*n1]
		w.colPlan.Execute(col, col)
		j2 := c0 + jj
		if j2 == 0 {
			continue // all twiddles are 1
		}
		// tbuf[k1] = W_n^(j2*k1); the exponent is reduced mod n
		// incrementally, so each twiddle is one table product (no error
		// accumulation).
		t := 0
		for k1 := 0; k1 < n1; k1++ {
			w.tbuf[k1] = f.tw(t)
			t += j2
			if t >= f.n {
				t -= f.n
			}
		}
		cmulv(col, col, w.tbuf)
	}
	for k1 := 0; k1 < n1; k1++ {
		row := scratch[k1*n2+c0 : k1*n2+c1]
		for jj := range row {
			row[jj] = g[jj*n1+k1]
		}
	}
}

// transposeInto writes dst[k2*n1+k1] = src[k1*n2+k2] for k2 in [k2lo, k2hi),
// in cache-friendly tiles.
func transposeInto(dst, src []complex128, n1, n2, k2lo, k2hi int) {
	const tile = 32
	for i2 := k2lo; i2 < k2hi; i2 += tile {
		m2 := min(i2+tile, k2hi)
		for i1 := 0; i1 < n1; i1 += tile {
			m1 := min(i1+tile, n1)
			for k2 := i2; k2 < m2; k2++ {
				drow := dst[k2*n1 : k2*n1+n1]
				for k1 := i1; k1 < m1; k1++ {
					drow[k1] = src[k1*n2+k2]
				}
			}
		}
	}
}

func (f *fourStep) clone() *fourStep {
	c := *f
	c.workers = make([]*fsWorker, len(f.workers))
	for i, w := range f.workers {
		c.workers[i] = &fsWorker{
			colPlan: w.colPlan.Clone(),
			rowPlan: w.rowPlan.Clone(),
			gbuf:    make([]complex128, len(w.gbuf)),
			tbuf:    make([]complex128, len(w.tbuf)),
		}
	}
	return &c
}
