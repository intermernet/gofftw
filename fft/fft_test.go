package fft

import (
	"math"
	"math/cmplx"
	"math/rand"
	"testing"
)

// naiveDFT is the O(n^2) reference implementation.
func naiveDFT(x []complex128, dir Direction) []complex128 {
	n := len(x)
	y := make([]complex128, n)
	for k := 0; k < n; k++ {
		var s complex128
		for j := 0; j < n; j++ {
			ang := float64(dir) * 2 * math.Pi * float64((j*k)%n) / float64(n)
			s += x[j] * cis(ang)
		}
		y[k] = s
	}
	return y
}

func randComplex(n int, rng *rand.Rand) []complex128 {
	x := make([]complex128, n)
	for i := range x {
		x[i] = complex(rng.Float64()*2-1, rng.Float64()*2-1)
	}
	return x
}

// relErr returns ||a-b||_2 / ||b||_2.
func relErr(a, b []complex128) float64 {
	var num, den float64
	for i := range a {
		d := a[i] - b[i]
		num += real(d)*real(d) + imag(d)*imag(d)
		den += real(b[i])*real(b[i]) + imag(b[i])*imag(b[i])
	}
	if den == 0 {
		return math.Sqrt(num)
	}
	return math.Sqrt(num / den)
}

const tol = 1e-9

var testSizes = func() []int {
	s := []int{}
	for n := 1; n <= 36; n++ {
		s = append(s, n)
	}
	s = append(s, 37, 41, 48, 60, 64, 74, 97, 100, 101, 120, 125, 127, 128,
		210, 231, 243, 256, 343, 500, 512, 625, 720, 1000, 1009, 1024, 2048)
	return s
}()

func TestForwardVsNaive(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	for _, n := range testSizes {
		x := randComplex(n, rng)
		want := naiveDFT(x, Forward)
		got := make([]complex128, n)
		NewPlan(n, Forward).Execute(got, x)
		if e := relErr(got, want); e > tol {
			t.Errorf("n=%d forward: relative error %g", n, e)
		}
	}
}

func TestBackwardVsNaive(t *testing.T) {
	rng := rand.New(rand.NewSource(2))
	for _, n := range testSizes {
		x := randComplex(n, rng)
		want := naiveDFT(x, Backward)
		got := make([]complex128, n)
		NewPlan(n, Backward).Execute(got, x)
		if e := relErr(got, want); e > tol {
			t.Errorf("n=%d backward: relative error %g", n, e)
		}
	}
}

func TestRoundTrip(t *testing.T) {
	rng := rand.New(rand.NewSource(3))
	for _, n := range testSizes {
		x := randComplex(n, rng)
		fp := NewPlan(n, Forward)
		bp := NewPlan(n, Backward)
		y := make([]complex128, n)
		z := make([]complex128, n)
		fp.Execute(y, x)
		bp.Execute(z, y)
		s := 1 / float64(n)
		for i := range z {
			z[i] = complex(real(z[i])*s, imag(z[i])*s)
		}
		if e := relErr(z, x); e > tol {
			t.Errorf("n=%d round trip: relative error %g", n, e)
		}
	}
}

func TestInPlace(t *testing.T) {
	rng := rand.New(rand.NewSource(4))
	for _, n := range []int{16, 27, 100, 1009} {
		x := randComplex(n, rng)
		want := make([]complex128, n)
		p := NewPlan(n, Forward)
		p.Execute(want, x)
		p.Execute(x, x) // in-place
		if e := relErr(x, want); e > tol {
			t.Errorf("n=%d in-place: relative error %g", n, e)
		}
	}
}

func TestPlanReuseAndClone(t *testing.T) {
	rng := rand.New(rand.NewSource(5))
	n := 360
	p := NewPlan(n, Forward)
	c := p.Clone()
	for iter := 0; iter < 3; iter++ {
		x := randComplex(n, rng)
		want := naiveDFT(x, Forward)
		got := make([]complex128, n)
		p.Execute(got, x)
		if e := relErr(got, want); e > tol {
			t.Errorf("reuse iter %d: relative error %g", iter, e)
		}
		c.Execute(got, x)
		if e := relErr(got, want); e > tol {
			t.Errorf("clone iter %d: relative error %g", iter, e)
		}
	}
}

func TestKnownValues(t *testing.T) {
	// FFT of [1,0,0,...] is all ones; FFT of all ones is [n,0,0,...].
	n := 8
	x := make([]complex128, n)
	x[0] = 1
	y := FFT(x)
	for i := range y {
		if cmplx.Abs(y[i]-1) > 1e-12 {
			t.Fatalf("impulse: y[%d] = %v, want 1", i, y[i])
		}
	}
	for i := range x {
		x[i] = 1
	}
	y = FFT(x)
	if cmplx.Abs(y[0]-complex(float64(n), 0)) > 1e-12 {
		t.Fatalf("DC: y[0] = %v, want %d", y[0], n)
	}
	for i := 1; i < n; i++ {
		if cmplx.Abs(y[i]) > 1e-12 {
			t.Fatalf("DC: y[%d] = %v, want 0", i, y[i])
		}
	}
}

func TestFFTIFFT(t *testing.T) {
	rng := rand.New(rand.NewSource(6))
	x := randComplex(1000, rng)
	if e := relErr(IFFT(FFT(x)), x); e > tol {
		t.Errorf("IFFT(FFT(x)): relative error %g", e)
	}
}

func TestR2C(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	for _, n := range testSizes {
		src := make([]float64, n)
		xc := make([]complex128, n)
		for i := range src {
			src[i] = rng.Float64()*2 - 1
			xc[i] = complex(src[i], 0)
		}
		want := naiveDFT(xc, Forward)[:n/2+1]
		got := make([]complex128, n/2+1)
		NewR2CPlan(n).Execute(got, src)
		if e := relErr(got, want); e > tol {
			t.Errorf("n=%d r2c: relative error %g", n, e)
		}
	}
}

func TestC2RRoundTrip(t *testing.T) {
	rng := rand.New(rand.NewSource(8))
	for _, n := range testSizes {
		src := make([]float64, n)
		for i := range src {
			src[i] = rng.Float64()*2 - 1
		}
		spec := make([]complex128, n/2+1)
		NewR2CPlan(n).Execute(spec, src)
		out := make([]float64, n)
		NewC2RPlan(n).Execute(out, spec)
		// c2r(r2c(x)) == n*x
		var num, den float64
		for i := range out {
			d := out[i] - float64(n)*src[i]
			num += d * d
			den += src[i] * src[i]
		}
		if e := math.Sqrt(num/den) / float64(n); e > tol {
			t.Errorf("n=%d c2r round trip: relative error %g", n, e)
		}
	}
}

func Test2DVsNaive(t *testing.T) {
	rng := rand.New(rand.NewSource(9))
	n0, n1 := 8, 12
	x := randComplex(n0*n1, rng)
	// Reference: naive transform rows, then columns.
	want := make([]complex128, n0*n1)
	copy(want, x)
	for r := 0; r < n0; r++ {
		copy(want[r*n1:(r+1)*n1], naiveDFT(want[r*n1:(r+1)*n1], Forward))
	}
	col := make([]complex128, n0)
	for c := 0; c < n1; c++ {
		for r := 0; r < n0; r++ {
			col[r] = want[r*n1+c]
		}
		col = naiveDFT(col, Forward)
		for r := 0; r < n0; r++ {
			want[r*n1+c] = col[r]
		}
	}
	got := make([]complex128, n0*n1)
	NewPlan2(n0, n1, Forward).Execute(got, x)
	if e := relErr(got, want); e > tol {
		t.Errorf("2D %dx%d: relative error %g", n0, n1, e)
	}
}

func Test3DRoundTrip(t *testing.T) {
	rng := rand.New(rand.NewSource(10))
	dims := []int{4, 6, 5}
	total := 4 * 6 * 5
	x := randComplex(total, rng)
	y := make([]complex128, total)
	NewPlanND(dims, Forward).Execute(y, x)
	NewPlanND(dims, Backward).Execute(y, y) // also exercises in-place
	s := 1 / float64(total)
	for i := range y {
		y[i] = complex(real(y[i])*s, imag(y[i])*s)
	}
	if e := relErr(y, x); e > tol {
		t.Errorf("3D round trip: relative error %g", e)
	}
}

func Test2DLargeParallel(t *testing.T) {
	// Big enough to engage the parallel path.
	rng := rand.New(rand.NewSource(11))
	n0, n1 := 64, 512
	x := randComplex(n0*n1, rng)
	got := make([]complex128, n0*n1)
	NewPlan2(n0, n1, Forward).Execute(got, x)
	// Reference via 1-D plans, serial.
	want := make([]complex128, n0*n1)
	copy(want, x)
	rp := NewPlan(n1, Forward)
	for r := 0; r < n0; r++ {
		row := want[r*n1 : (r+1)*n1]
		rp.Execute(row, row)
	}
	cp := NewPlan(n0, Forward)
	col := make([]complex128, n0)
	for c := 0; c < n1; c++ {
		for r := 0; r < n0; r++ {
			col[r] = want[r*n1+c]
		}
		cp.Execute(col, col)
		for r := 0; r < n0; r++ {
			want[r*n1+c] = col[r]
		}
	}
	if e := relErr(got, want); e > tol {
		t.Errorf("2D parallel %dx%d: relative error %g", n0, n1, e)
	}
}

// TestFourStepVsStandard checks the four-step path against the standard
// mixed-radix path on the same data by toggling the size threshold.
func TestFourStepVsStandard(t *testing.T) {
	saved := fourStepMin
	defer func() { fourStepMin = saved }()
	rng := rand.New(rand.NewSource(13))
	for _, n := range []int{1 << 13, 3 * 4096, 6250, 60000, 4 * 27 * 25 * 7} {
		x := randComplex(n, rng)
		fourStepMin = 1 << 30 // force standard path
		want := make([]complex128, n)
		NewPlan(n, Forward).Execute(want, x)
		wantB := make([]complex128, n)
		NewPlan(n, Backward).Execute(wantB, x)

		fourStepMin = 256 // force four-step path (sub-plans stay standard)
		got := make([]complex128, n)
		p := NewPlan(n, Forward)
		p.Execute(got, x)
		if e := relErr(got, want); e > tol {
			t.Errorf("n=%d four-step forward: relative error %g", n, e)
		}
		// Clone and in-place execution.
		copy(got, x)
		p.Clone().Execute(got, got)
		if e := relErr(got, want); e > tol {
			t.Errorf("n=%d four-step clone in-place: relative error %g", n, e)
		}
		NewPlan(n, Backward).Execute(got, x)
		if e := relErr(got, wantB); e > tol {
			t.Errorf("n=%d four-step backward: relative error %g", n, e)
		}
	}
}

// TestFourStepproduction exercises the real threshold with a large round
// trip (also covers Bluestein-over-four-step for a large prime).
func TestFourStepProduction(t *testing.T) {
	rng := rand.New(rand.NewSource(14))
	for _, n := range []int{1 << 17, 3 << 16, 131071 /* prime -> Bluestein */} {
		x := randComplex(n, rng)
		y := make([]complex128, n)
		NewPlan(n, Forward).Execute(y, x)
		NewPlan(n, Backward).Execute(y, y)
		s := 1 / float64(n)
		for i := range y {
			y[i] = complex(real(y[i])*s, imag(y[i])*s)
		}
		if e := relErr(y, x); e > tol {
			t.Errorf("n=%d large round trip: relative error %g", n, e)
		}
	}
}

func TestLinearity(t *testing.T) {
	rng := rand.New(rand.NewSource(12))
	n := 96
	p := NewPlan(n, Forward)
	x := randComplex(n, rng)
	y := randComplex(n, rng)
	fx := make([]complex128, n)
	fy := make([]complex128, n)
	fxy := make([]complex128, n)
	sum := make([]complex128, n)
	p.Execute(fx, x)
	p.Execute(fy, y)
	for i := range sum {
		sum[i] = 2*x[i] + 3i*y[i]
	}
	p.Execute(fxy, sum)
	for i := range sum {
		sum[i] = 2*fx[i] + 3i*fy[i]
	}
	if e := relErr(fxy, sum); e > tol {
		t.Errorf("linearity: relative error %g", e)
	}
}
