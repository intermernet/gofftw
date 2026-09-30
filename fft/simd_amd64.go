//go:build goexperiment.simd && amd64 && go1.27

// Experimental SIMD codelets using the simd/archsimd package (Go 1.27+,
// GOEXPERIMENT=simd, amd64 only for now). Each kernel processes two
// complex128 values per 256-bit vector; scalar tails handle odd m. The
// scalar kernels remain the fallback when AVX/FMA is unavailable, and the
// only implementation on other builds.
//
// This targets the amd64 archsimd API as revised in Go 1.27 (the Go 1.26
// API is incompatible — method names changed, see below); the go1.27 build
// constraint keeps this file out of the build on older toolchains so they
// fall back to the scalar kernels instead of failing to compile. The new
// portable simd package (also new in 1.27) was evaluated instead of
// archsimd here, but its Float64s type has no lane-shuffle or fused
// multiply-add-subtract operations — only uniform elementwise ops — so it
// cannot express the interleaved-complex128 tricks below (real/imag lane
// swaps, 128-bit half blends) without switching the whole library to a
// split real/imaginary (SoA) layout. archsimd remains the only option for
// these kernels.

package fft

import (
	"simd/archsimd"
	"unsafe"
)

func init() {
	if archsimd.X86.AVX() && archsimd.X86.FMA() {
		bf2v = bf2SIMD
		bf3v = bf3SIMD
		bf4v = bf4SIMD
		bf5v = bf5SIMD
		cmulv = cmulSIMD
	}
}

// fl reinterprets a complex128 slice as its underlying float64 pairs.
func fl(x []complex128) []float64 {
	return unsafe.Slice((*float64)(unsafe.Pointer(unsafe.SliceData(x))), 2*len(x))
}

// cmul2 multiplies two vectors each holding two packed complex128 values:
// [ar, ai, br, bi] * [cr, ci, dr, di]. GOTCHA: MulAddEvenSubOdd's doc says
// "+z for even lanes, -z for odd lanes", but the actual hardware behavior
// (verified empirically against go1.27.0, VFMADDSUB213PD) is the reverse:
// even lanes subtract, odd lanes add — the same doc/hardware mismatch that
// affected Go 1.26's MulAddSub, just carried over under the new name. We
// rely on the verified (even=sub, odd=add) behavior here, giving
// [ar*cr - ai*ci, ai*cr + ar*ci, ...].
func cmul2(a, b archsimd.Float64x4) archsimd.Float64x4 {
	br := b.ConcatPermuteScalarsGrouped(0, 0, b) // [cr, cr, dr, dr]
	bi := b.ConcatPermuteScalarsGrouped(1, 1, b) // [ci, ci, di, di]
	t := a.ConcatPermuteScalarsGrouped(1, 0, a).Mul(bi)
	return a.MulAddEvenSubOdd(br, t)
}

func cmulSIMD(dst, a, b []complex128) {
	n := len(dst)
	df, af, bf := fl(dst), fl(a), fl(b)
	i := 0
	for ; i+4 <= 2*n; i += 4 {
		va := archsimd.LoadFloat64x4(af[i:])
		vb := archsimd.LoadFloat64x4(bf[i:])
		cmul2(va, vb).Store(df[i:])
	}
	if i < 2*n {
		dst[n-1] = a[n-1] * b[n-1]
	}
}

func bf2SIMD(x []complex128, n, m int, tw []complex128) {
	if m < 2 {
		bf2(x, n, m, tw)
		return
	}
	twf := fl(tw)
	fm := 2 * m
	for bc := 0; bc < n; bc += 2 * m {
		c0 := x[bc : bc+m]
		c1 := x[bc+m : bc+2*m]
		x0, x1 := fl(c0), fl(c1)
		for j := 0; j+4 <= fm; j += 4 {
			t := cmul2(archsimd.LoadFloat64x4(x1[j:]), archsimd.LoadFloat64x4(twf[j:]))
			v := archsimd.LoadFloat64x4(x0[j:])
			v.Add(t).Store(x0[j:])
			v.Sub(t).Store(x1[j:])
		}
		if m%2 == 1 {
			t := c1[m-1] * tw[m-1]
			c1[m-1] = c0[m-1] - t
			c0[m-1] += t
		}
	}
}

func bf3SIMD(x []complex128, n, m int, tw []complex128, sign float64) {
	if m < 2 {
		bf3(x, n, m, tw, sign)
		return
	}
	c := sign * sqrt3over2
	cv := archsimd.LoadFloat64x4Array(&[4]float64{-c, c, -c, c})
	half := archsimd.BroadcastFloat64x4(0.5)
	tw1, tw2 := tw[:m], tw[m:2*m]
	t1f, t2f := fl(tw1), fl(tw2)
	fm := 2 * m
	for bc := 0; bc < n; bc += 3 * m {
		c0 := x[bc : bc+m]
		c1 := x[bc+m : bc+2*m]
		c2 := x[bc+2*m : bc+3*m]
		x0, x1, x2 := fl(c0), fl(c1), fl(c2)
		for j := 0; j+4 <= fm; j += 4 {
			t0 := archsimd.LoadFloat64x4(x0[j:])
			t1 := cmul2(archsimd.LoadFloat64x4(x1[j:]), archsimd.LoadFloat64x4(t1f[j:]))
			t2 := cmul2(archsimd.LoadFloat64x4(x2[j:]), archsimd.LoadFloat64x4(t2f[j:]))
			s := t1.Add(t2)
			d := t1.Sub(t2)
			m1 := t0.Sub(s.Mul(half))
			e := d.ConcatPermuteScalarsGrouped(1, 0, d).Mul(cv)
			t0.Add(s).Store(x0[j:])
			m1.Add(e).Store(x1[j:])
			m1.Sub(e).Store(x2[j:])
		}
		if m%2 == 1 {
			j := m - 1
			t0 := c0[j]
			t1 := c1[j] * tw1[j]
			t2 := c2[j] * tw2[j]
			s := t1 + t2
			d := t1 - t2
			m1 := complex(real(t0)-0.5*real(s), imag(t0)-0.5*imag(s))
			e := complex(-c*imag(d), c*real(d))
			c0[j] = t0 + s
			c1[j] = m1 + e
			c2[j] = m1 - e
		}
	}
}

func bf4SIMD(x []complex128, n, m int, tw []complex128, sign float64) {
	sv := archsimd.LoadFloat64x4Array(&[4]float64{-sign, sign, -sign, sign})
	if m == 1 {
		xf := fl(x)
		for b := 0; b+8 <= 2*n; b += 8 {
			v01 := archsimd.LoadFloat64x4(xf[b:])       // [t0, t1]
			v23 := archsimd.LoadFloat64x4(xf[b+4:])     // [t2, t3]
			sum := v01.Add(v23)                         // [a, c]
			dif := v01.Sub(v23)                         // [s, d]
			p := sum.ConcatPermute128Scalars(0, 2, dif) // [a, s]
			q := sum.ConcatPermute128Scalars(1, 3, dif) // [c, d]
			eq := q.ConcatPermuteScalarsGrouped(1, 0, q).Mul(sv)
			r := q.ConcatPermute128Scalars(0, 3, eq) // [c, e] with e = sign*i*d
			p.Add(r).Store(xf[b:])                   // [a+c, s+e]
			p.Sub(r).Store(xf[b+4:])                 // [a-c, s-e]
		}
		return
	}
	tw1, tw2, tw3 := tw[:m], tw[m:2*m], tw[2*m:3*m]
	t1f, t2f, t3f := fl(tw1), fl(tw2), fl(tw3)
	fm := 2 * m
	for bc := 0; bc < n; bc += 4 * m {
		c0 := x[bc : bc+m]
		c1 := x[bc+m : bc+2*m]
		c2 := x[bc+2*m : bc+3*m]
		c3 := x[bc+3*m : bc+4*m]
		x0, x1, x2, x3 := fl(c0), fl(c1), fl(c2), fl(c3)
		for j := 0; j+4 <= fm; j += 4 {
			t0 := archsimd.LoadFloat64x4(x0[j:])
			t1 := cmul2(archsimd.LoadFloat64x4(x1[j:]), archsimd.LoadFloat64x4(t1f[j:]))
			t2 := cmul2(archsimd.LoadFloat64x4(x2[j:]), archsimd.LoadFloat64x4(t2f[j:]))
			t3 := cmul2(archsimd.LoadFloat64x4(x3[j:]), archsimd.LoadFloat64x4(t3f[j:]))
			a := t0.Add(t2)
			s := t0.Sub(t2)
			c := t1.Add(t3)
			d := t1.Sub(t3)
			e := d.ConcatPermuteScalarsGrouped(1, 0, d).Mul(sv)
			a.Add(c).Store(x0[j:])
			s.Add(e).Store(x1[j:])
			a.Sub(c).Store(x2[j:])
			s.Sub(e).Store(x3[j:])
		}
		if m%2 == 1 {
			j := m - 1
			t0 := c0[j]
			t1 := c1[j] * tw1[j]
			t2 := c2[j] * tw2[j]
			t3 := c3[j] * tw3[j]
			a := t0 + t2
			s := t0 - t2
			cc := t1 + t3
			d := t1 - t3
			e := complex(-sign*imag(d), sign*real(d))
			c0[j] = a + cc
			c1[j] = s + e
			c2[j] = a - cc
			c3[j] = s - e
		}
	}
}

func bf5SIMD(x []complex128, n, m int, tw []complex128, sign float64) {
	if m < 2 {
		bf5(x, n, m, tw, sign)
		return
	}
	sv := archsimd.LoadFloat64x4Array(&[4]float64{-sign, sign, -sign, sign})
	tr11v := archsimd.BroadcastFloat64x4(cos2pi5)
	tr12v := archsimd.BroadcastFloat64x4(cos4pi5)
	ti11v := archsimd.BroadcastFloat64x4(sin2pi5)
	ti12v := archsimd.BroadcastFloat64x4(sin4pi5)
	tw1, tw2, tw3, tw4 := tw[:m], tw[m:2*m], tw[2*m:3*m], tw[3*m:4*m]
	t1f, t2f, t3f, t4f := fl(tw1), fl(tw2), fl(tw3), fl(tw4)
	fm := 2 * m
	for bc := 0; bc < n; bc += 5 * m {
		c0 := x[bc : bc+m]
		c1 := x[bc+m : bc+2*m]
		c2 := x[bc+2*m : bc+3*m]
		c3 := x[bc+3*m : bc+4*m]
		c4 := x[bc+4*m : bc+5*m]
		x0, x1, x2, x3, x4 := fl(c0), fl(c1), fl(c2), fl(c3), fl(c4)
		for j := 0; j+4 <= fm; j += 4 {
			t0 := archsimd.LoadFloat64x4(x0[j:])
			t1 := cmul2(archsimd.LoadFloat64x4(x1[j:]), archsimd.LoadFloat64x4(t1f[j:]))
			t2 := cmul2(archsimd.LoadFloat64x4(x2[j:]), archsimd.LoadFloat64x4(t2f[j:]))
			t3 := cmul2(archsimd.LoadFloat64x4(x3[j:]), archsimd.LoadFloat64x4(t3f[j:]))
			t4 := cmul2(archsimd.LoadFloat64x4(x4[j:]), archsimd.LoadFloat64x4(t4f[j:]))
			a1 := t1.Add(t4)
			b1 := t1.Sub(t4)
			a2 := t2.Add(t3)
			b2 := t2.Sub(t3)
			c1v := a2.MulAdd(tr12v, a1.MulAdd(tr11v, t0))
			c2v := a2.MulAdd(tr11v, a1.MulAdd(tr12v, t0))
			s1 := b2.MulAdd(ti12v, b1.Mul(ti11v))
			s2 := b1.Mul(ti12v).Sub(b2.Mul(ti11v))
			e1 := s1.ConcatPermuteScalarsGrouped(1, 0, s1).Mul(sv)
			e2 := s2.ConcatPermuteScalarsGrouped(1, 0, s2).Mul(sv)
			t0.Add(a1).Add(a2).Store(x0[j:])
			c1v.Add(e1).Store(x1[j:])
			c2v.Add(e2).Store(x2[j:])
			c2v.Sub(e2).Store(x3[j:])
			c1v.Sub(e1).Store(x4[j:])
		}
		if m%2 == 1 {
			j := m - 1
			t0 := c0[j]
			t1 := c1[j] * tw1[j]
			t2 := c2[j] * tw2[j]
			t3 := c3[j] * tw3[j]
			t4 := c4[j] * tw4[j]
			a1 := t1 + t4
			b1 := t1 - t4
			a2 := t2 + t3
			b2 := t2 - t3
			cc1 := complex(real(t0)+cos2pi5*real(a1)+cos4pi5*real(a2),
				imag(t0)+cos2pi5*imag(a1)+cos4pi5*imag(a2))
			cc2 := complex(real(t0)+cos4pi5*real(a1)+cos2pi5*real(a2),
				imag(t0)+cos4pi5*imag(a1)+cos2pi5*imag(a2))
			s1 := complex(sin2pi5*real(b1)+sin4pi5*real(b2),
				sin2pi5*imag(b1)+sin4pi5*imag(b2))
			s2 := complex(sin4pi5*real(b1)-sin2pi5*real(b2),
				sin4pi5*imag(b1)-sin2pi5*imag(b2))
			e1 := complex(-sign*imag(s1), sign*real(s1))
			e2 := complex(-sign*imag(s2), sign*real(s2))
			c0[j] = t0 + a1 + a2
			c1[j] = cc1 + e1
			c2[j] = cc2 + e2
			c3[j] = cc2 - e2
			c4[j] = cc1 - e1
		}
	}
}
