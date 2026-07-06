package fft

// Butterfly kernels. Each processes the whole array x (length n) for one
// stage: blocks of length radix*m, combining radix sub-transforms of length
// m. sign is -1 for Forward and +1 for Backward; the twiddle tables already
// carry the direction, sign is needed only for the hard-coded +/-i and
// sin-constant terms inside the codelets.

// Dispatch points overridden by the SIMD build (see simd_amd64.go). The
// defaults are the scalar kernels below.
var (
	bf2v  = bf2
	bf3v  = bf3
	bf4v  = bf4
	bf5v  = bf5
	cmulv = cmulScalar
)

// cmulScalar computes dst[i] = a[i] * b[i]. dst may alias a or b.
func cmulScalar(dst, a, b []complex128) {
	for i := range dst {
		dst[i] = a[i] * b[i]
	}
}

func (st *stage) apply(x []complex128, n int, sign float64) {
	switch st.radix {
	case 2:
		bf2v(x, n, st.m, st.tw)
	case 3:
		bf3v(x, n, st.m, st.tw, sign)
	case 4:
		bf4v(x, n, st.m, st.tw, sign)
	case 5:
		bf5v(x, n, st.m, st.tw, sign)
	default:
		bfGeneric(x, n, st.m, st.radix, st.tw, st.wr)
	}
}

func bf2(x []complex128, n, m int, tw []complex128) {
	if m == 1 {
		for b := 0; b+1 < n; b += 2 {
			t := x[b+1]
			x[b+1] = x[b] - t
			x[b] += t
		}
		return
	}
	step := 2 * m
	for b := 0; b < n; b += step {
		x0 := x[b : b+m : b+m]
		x1 := x[b+m : b+2*m : b+2*m]
		twm := tw[:m]
		for j := 0; j < m; j++ {
			t := x1[j] * twm[j]
			x1[j] = x0[j] - t
			x0[j] += t
		}
	}
}

const sqrt3over2 = 0.86602540378443864676

func bf3(x []complex128, n, m int, tw []complex128, sign float64) {
	step := 3 * m
	c := sign * sqrt3over2
	for b := 0; b < n; b += step {
		x0 := x[b : b+m : b+m]
		x1 := x[b+m : b+2*m : b+2*m]
		x2 := x[b+2*m : b+3*m : b+3*m]
		tw1 := tw[:m]
		tw2 := tw[m : 2*m : 2*m]
		for j := 0; j < m; j++ {
			t0 := x0[j]
			t1 := x1[j] * tw1[j]
			t2 := x2[j] * tw2[j]
			s := t1 + t2
			d := t1 - t2
			m1 := complex(real(t0)-0.5*real(s), imag(t0)-0.5*imag(s))
			// e = sign * i * sqrt(3)/2 * d
			e := complex(-c*imag(d), c*real(d))
			x0[j] = t0 + s
			x1[j] = m1 + e
			x2[j] = m1 - e
		}
	}
}

func bf4(x []complex128, n, m int, tw []complex128, sign float64) {
	if m == 1 {
		for b := 0; b+3 < n; b += 4 {
			t0, t1, t2, t3 := x[b], x[b+1], x[b+2], x[b+3]
			a := t0 + t2
			s := t0 - t2
			c := t1 + t3
			d := t1 - t3
			// e = sign * i * d  (Forward: -i*d, Backward: +i*d)
			e := complex(-sign*imag(d), sign*real(d))
			x[b] = a + c
			x[b+1] = s + e
			x[b+2] = a - c
			x[b+3] = s - e
		}
		return
	}
	step := 4 * m
	for b := 0; b < n; b += step {
		// Sub-slices of exactly m elements let the compiler eliminate
		// bounds checks in the inner loop.
		x0 := x[b : b+m : b+m]
		x1 := x[b+m : b+2*m : b+2*m]
		x2 := x[b+2*m : b+3*m : b+3*m]
		x3 := x[b+3*m : b+4*m : b+4*m]
		tw1 := tw[:m]
		tw2 := tw[m : 2*m : 2*m]
		tw3 := tw[2*m : 3*m : 3*m]
		for j := 0; j < m; j++ {
			t0 := x0[j]
			t1 := x1[j] * tw1[j]
			t2 := x2[j] * tw2[j]
			t3 := x3[j] * tw3[j]
			a := t0 + t2
			s := t0 - t2
			c := t1 + t3
			d := t1 - t3
			e := complex(-sign*imag(d), sign*real(d))
			x0[j] = a + c
			x1[j] = s + e
			x2[j] = a - c
			x3[j] = s - e
		}
	}
}

const (
	cos2pi5 = 0.30901699437494742410  // cos(2*pi/5)
	sin2pi5 = 0.95105651629515357212  // sin(2*pi/5)
	cos4pi5 = -0.80901699437494742410 // cos(4*pi/5)
	sin4pi5 = 0.58778525229247312917  // sin(4*pi/5)
)

func bf5(x []complex128, n, m int, tw []complex128, sign float64) {
	step := 5 * m
	for b := 0; b < n; b += step {
		x0 := x[b : b+m : b+m]
		x1 := x[b+m : b+2*m : b+2*m]
		x2 := x[b+2*m : b+3*m : b+3*m]
		x3 := x[b+3*m : b+4*m : b+4*m]
		x4 := x[b+4*m : b+5*m : b+5*m]
		tw1 := tw[:m]
		tw2 := tw[m : 2*m : 2*m]
		tw3 := tw[2*m : 3*m : 3*m]
		tw4 := tw[3*m : 4*m : 4*m]
		for j := 0; j < m; j++ {
			t0 := x0[j]
			t1 := x1[j] * tw1[j]
			t2 := x2[j] * tw2[j]
			t3 := x3[j] * tw3[j]
			t4 := x4[j] * tw4[j]
			a1 := t1 + t4
			b1 := t1 - t4
			a2 := t2 + t3
			b2 := t2 - t3
			c1 := complex(real(t0)+cos2pi5*real(a1)+cos4pi5*real(a2),
				imag(t0)+cos2pi5*imag(a1)+cos4pi5*imag(a2))
			c2 := complex(real(t0)+cos4pi5*real(a1)+cos2pi5*real(a2),
				imag(t0)+cos4pi5*imag(a1)+cos2pi5*imag(a2))
			s1 := complex(sin2pi5*real(b1)+sin4pi5*real(b2),
				sin2pi5*imag(b1)+sin4pi5*imag(b2))
			s2 := complex(sin4pi5*real(b1)-sin2pi5*real(b2),
				sin4pi5*imag(b1)-sin2pi5*imag(b2))
			// e = sign * i * s  (Forward: y1 = c1 - i*s1, etc.)
			e1 := complex(-sign*imag(s1), sign*real(s1))
			e2 := complex(-sign*imag(s2), sign*real(s2))
			x0[j] = t0 + a1 + a2
			x1[j] = c1 + e1
			x2[j] = c2 + e2
			x3[j] = c2 - e2
			x4[j] = c1 - e1
		}
	}
}

// bfGeneric handles any remaining prime radix r <= maxRadix with a direct
// O(r^2) DFT per group. wr[k] = exp(dir*2*pi*i*k/r).
func bfGeneric(x []complex128, n, m, r int, tw, wr []complex128) {
	var buf [maxRadix]complex128
	step := r * m
	for b := 0; b < n; b += step {
		blk := x[b : b+step]
		for j := 0; j < m; j++ {
			buf[0] = blk[j]
			for q := 1; q < r; q++ {
				buf[q] = blk[j+q*m] * tw[(q-1)*m+j]
			}
			acc := buf[0]
			for q := 1; q < r; q++ {
				acc += buf[q]
			}
			blk[j] = acc
			for qq := 1; qq < r; qq++ {
				acc := buf[0]
				idx := 0
				for q := 1; q < r; q++ {
					idx += qq
					if idx >= r {
						idx -= r
					}
					acc += buf[q] * wr[idx]
				}
				blk[j+qq*m] = acc
			}
		}
	}
}
