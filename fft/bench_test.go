package fft

import (
	"fmt"
	"math/rand"
	"testing"
)

func benchC2C(b *testing.B, n int) {
	rng := rand.New(rand.NewSource(42))
	x := randComplex(n, rng)
	y := make([]complex128, n)
	p := NewPlan(n, Forward)
	b.SetBytes(int64(n * 16))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		p.Execute(y, x)
	}
}

func BenchmarkC2C(b *testing.B) {
	for _, n := range []int{64, 256, 1024, 4096, 65536, 1 << 18, 1 << 20, 1 << 22} {
		b.Run(fmt.Sprintf("pow2-%d", n), func(b *testing.B) { benchC2C(b, n) })
	}
	for _, n := range []int{1000, 1200, 2187, 100000, 300000} {
		b.Run(fmt.Sprintf("mixed-%d", n), func(b *testing.B) { benchC2C(b, n) })
	}
	for _, n := range []int{1021, 10007} {
		b.Run(fmt.Sprintf("prime-%d", n), func(b *testing.B) { benchC2C(b, n) })
	}
}

func BenchmarkR2C(b *testing.B) {
	for _, n := range []int{1024, 65536, 1 << 20} {
		b.Run(fmt.Sprintf("%d", n), func(b *testing.B) {
			rng := rand.New(rand.NewSource(42))
			x := make([]float64, n)
			for i := range x {
				x[i] = rng.Float64()
			}
			y := make([]complex128, n/2+1)
			p := NewR2CPlan(n)
			b.SetBytes(int64(n * 8))
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				p.Execute(y, x)
			}
		})
	}
}

func Benchmark2D(b *testing.B) {
	for _, n := range []int{256, 512, 1024} {
		b.Run(fmt.Sprintf("%dx%d", n, n), func(b *testing.B) {
			rng := rand.New(rand.NewSource(42))
			x := randComplex(n*n, rng)
			y := make([]complex128, n*n)
			p := NewPlan2(n, n, Forward)
			b.SetBytes(int64(n * n * 16))
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				p.Execute(y, x)
			}
		})
	}
}

func BenchmarkPlanCreation(b *testing.B) {
	for _, n := range []int{1024, 1 << 20} {
		b.Run(fmt.Sprintf("%d", n), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				_ = NewPlan(n, Forward)
			}
		})
	}
}
