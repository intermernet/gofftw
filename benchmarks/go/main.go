// Command bench_go is a standalone benchmark harness for gofftw, used by
// the benchmarks/ suite to produce numbers directly comparable to the C
// FFTW3 harness in benchmarks/c/bench.c. It is intentionally not a `go
// test` benchmark: both harnesses hand-roll the same warmup/timed-loop
// methodology (see bench.c) so the two languages are measured identically
// rather than each using its own idiom.
//
// Usage:
//
//	bench_go -label=NAME [-warmup=N] [-mintime-ms=N] SIZE:CATEGORY ...
//
// Output (stdout): a "#lang=..." metadata line, a CSV header, then one CSV
// row per size: label,size,category,plan_ns,exec_ns_per_op,iterations,mb_per_s
package main

import (
	"flag"
	"fmt"
	"math"
	"os"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/intermernet/gofftw/fft"
)

func main() {
	label := flag.String("label", "go", "label to identify this run in output")
	warmup := flag.Int("warmup", 3, "warmup iterations before timing")
	minMS := flag.Int("mintime-ms", 300, "minimum timed-loop duration per size, in milliseconds")
	flag.Parse()

	fmt.Printf("#lang=Go,go_version=%s,goarch=%s,goos=%s,goexperiment=%s\n",
		runtime.Version(), runtime.GOARCH, runtime.GOOS, os.Getenv("GOEXPERIMENT"))
	fmt.Println("label,size,category,plan_ns,exec_ns_per_op,iterations,mb_per_s")

	minDur := time.Duration(*minMS) * time.Millisecond

	for _, tok := range flag.Args() {
		n, category, err := parseToken(tok)
		if err != nil {
			fmt.Fprintf(os.Stderr, "bench_go: %v\n", err)
			os.Exit(1)
		}
		runOne(*label, n, category, *warmup, minDur)
	}
}

func parseToken(tok string) (int, string, error) {
	parts := strings.SplitN(tok, ":", 2)
	if len(parts) != 2 {
		return 0, "", fmt.Errorf("bad size token %q, want N:category", tok)
	}
	n, err := strconv.Atoi(parts[0])
	if err != nil || n <= 0 {
		return 0, "", fmt.Errorf("bad size token %q", tok)
	}
	return n, parts[1], nil
}

// genInput matches bench.c's input generation exactly (same formula, same
// argument order) so both harnesses transform identical data.
func genInput(n int) []complex128 {
	x := make([]complex128, n)
	for i := range x {
		theta := 2 * math.Pi * float64(i) / float64(n)
		x[i] = complex(math.Sin(theta), math.Cos(theta))
	}
	return x
}

// planMinDur is the minimum total time to spend on repeated plan creation
// when measuring plan-creation cost. A single time.Now()/time.Since() pair
// around one NewPlan call can be small enough (nanoseconds to low
// microseconds for small n) to be dominated by scheduler/timer-resolution
// noise, occasionally reading back as ~0. Timing a time-boxed loop of
// creations as one block and dividing by the rep count -- the same
// technique the timed execute loop below uses -- self-scales the rep count
// (many reps for tiny/fast n, few for huge/slow n) and gives a stable
// reading. gofftw does no cross-call caching (each NewPlan is independent
// work), so this measures genuine repeated cold-plan-creation cost, not an
// artificially warmed cache.
const planMinDur = 5 * time.Millisecond

func runOne(label string, n int, category string, warmup int, minDur time.Duration) {
	x := genInput(n)
	y := make([]complex128, n)

	var p *fft.Plan
	reps := 0
	t0 := time.Now()
	for time.Since(t0) < planMinDur || reps == 0 {
		p = fft.NewPlan(n, fft.Forward)
		reps++
	}
	planNS := float64(time.Since(t0).Nanoseconds()) / float64(reps)

	for i := 0; i < warmup; i++ {
		p.Execute(y, x)
	}

	iterations := 0
	start := time.Now()
	elapsed := time.Duration(0)
	for elapsed < minDur {
		p.Execute(y, x)
		iterations++
		elapsed = time.Since(start)
	}

	execNSPerOp := float64(elapsed.Nanoseconds()) / float64(iterations)
	mbPerSec := float64(n) * 16 * float64(iterations) / elapsed.Seconds() / 1e6

	fmt.Printf("%s,%d,%s,%.1f,%.1f,%d,%.2f\n", label, n, category, planNS, execNSPerOp, iterations, mbPerSec)
}
