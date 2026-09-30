// Command benchmarks builds and runs the gofftw-vs-FFTW3 comparison suite
// and writes benchmarks/results/report.md. It is the single entry point
// for the whole suite and is itself the "cross-platform script" requested:
// Go is already a dependency of this repo and runs identically on every
// platform Go supports, so `go run ./benchmarks` needs no separate
// .sh/.ps1 wrappers to stay cross-platform.
//
// It builds and runs three variants where possible:
//   - C (FFTW3), compiled with the system C compiler (cc/gcc/clang)
//   - Go (scalar), the default gofftw build
//   - Go (SIMD), gofftw built with GOEXPERIMENT=simd (Go 1.27+, amd64 only)
//
// Any variant that can't be built on the current machine (no C compiler,
// no FFTW3 headers/libs, GOEXPERIMENT=simd unavailable) is skipped with a
// clear diagnostic, and the report is generated from whatever succeeded.
package main

import (
	"bytes"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"
)

// sizeSpec mirrors the size/category set in fft/bench_test.go's
// BenchmarkC2C, so results here are directly comparable to that.
type sizeSpec struct {
	n        int
	category string
}

var sizes = []sizeSpec{
	{64, "pow2"}, {256, "pow2"}, {1024, "pow2"}, {4096, "pow2"},
	{65536, "pow2"}, {262144, "pow2"}, {1048576, "pow2"}, {4194304, "pow2"},
	{1000, "mixed"}, {1200, "mixed"}, {2187, "mixed"}, {100000, "mixed"}, {300000, "mixed"},
	{1021, "prime"}, {10007, "prime"},
}

type result struct {
	label      string
	n          int
	category   string
	planNS     float64
	execNSOp   float64
	iterations int
	mbPerSec   float64
}

type variant struct {
	label string // column header / CSV label
	meta  map[string]string
	rows  []result
	skip  string // non-empty explains why this variant was skipped
}

func main() {
	warmup := flag.Int("warmup", 3, "warmup iterations before timing each size")
	minMS := flag.Int("mintime-ms", 300, "minimum timed-loop duration per size, in milliseconds")
	flag.Parse()

	repoRoot, err := findRepoRoot()
	if err != nil {
		fatal("could not locate repo root: %v", err)
	}
	resultsDir := filepath.Join(repoRoot, "benchmarks", "results")
	binDir := filepath.Join(resultsDir, "bin")
	if err := os.MkdirAll(binDir, 0o755); err != nil {
		fatal("creating results dir: %v", err)
	}

	exe := ""
	if runtime.GOOS == "windows" {
		exe = ".exe"
	}

	var variants []variant

	// --- Go (scalar) ---
	goScalarBin := filepath.Join(binDir, "bench_go"+exe)
	fmt.Println("==> building Go (scalar)...")
	if err := buildGo(repoRoot, goScalarBin, nil); err != nil {
		variants = append(variants, variant{label: "Go (scalar)", skip: err.Error()})
	} else {
		fmt.Println("==> running Go (scalar)...")
		v := runVariant(goScalarBin, nil, "Go (scalar)", *warmup, *minMS)
		variants = append(variants, v)
	}

	// --- Go (SIMD), best-effort ---
	goSIMDBin := filepath.Join(binDir, "bench_go_simd"+exe)
	fmt.Println("==> building Go (SIMD, GOEXPERIMENT=simd)...")
	simdEnv := append(os.Environ(), "GOEXPERIMENT=simd")
	if err := buildGo(repoRoot, goSIMDBin, simdEnv); err != nil {
		variants = append(variants, variant{label: "Go (SIMD)", skip: "GOEXPERIMENT=simd build failed (likely Go <1.27 or non-amd64): " + err.Error()})
	} else {
		fmt.Println("==> running Go (SIMD)...")
		v := runVariant(goSIMDBin, []string{"GOEXPERIMENT=simd"}, "Go (SIMD)", *warmup, *minMS)
		variants = append(variants, v)
	}

	// --- C (FFTW3) ---
	fmt.Println("==> detecting C compiler and FFTW3...")
	cBin := filepath.Join(binDir, "bench_c"+exe)
	if strategy, err := buildC(repoRoot, cBin); err != nil {
		variants = append(variants, variant{label: "C (FFTW3)", skip: err.Error()})
	} else {
		fmt.Printf("==> running C (FFTW3) [linked %s]...\n", strategy)
		v := runVariant(cBin, nil, "C (FFTW3)", *warmup, *minMS)
		variants = append(variants, v)
	}

	for _, v := range variants {
		if v.skip != "" {
			fmt.Printf("==> SKIPPED %s: %s\n", v.label, v.skip)
		} else {
			writeRawCSV(filepath.Join(resultsDir, rawFileName(v.label)), v)
		}
	}

	report := renderReport(variants, *warmup, *minMS)
	reportPath := filepath.Join(resultsDir, "report.md")
	if err := os.WriteFile(reportPath, []byte(report), 0o644); err != nil {
		fatal("writing report: %v", err)
	}
	fmt.Printf("==> wrote %s\n", reportPath)
}

func fatal(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "benchmarks: "+format+"\n", args...)
	os.Exit(1)
}

// findRepoRoot locates the module root relative to this source file,
// rather than trusting the process's current directory.
func findRepoRoot() (string, error) {
	_, thisFile, _, ok := runtime.Caller(0)
	if !ok {
		return "", fmt.Errorf("runtime.Caller failed")
	}
	return filepath.Dir(filepath.Dir(thisFile)), nil // benchmarks/main.go -> repo root
}

func sizeArgs() []string {
	args := make([]string, len(sizes))
	for i, s := range sizes {
		args[i] = fmt.Sprintf("%d:%s", s.n, s.category)
	}
	return args
}

// ---- Go build ----

func buildGo(repoRoot, outPath string, env []string) error {
	cmd := exec.Command("go", "build", "-o", outPath, "./benchmarks/go")
	cmd.Dir = repoRoot
	if env != nil {
		cmd.Env = env
	}
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("go build failed: %v\n%s", err, stderr.String())
	}
	return nil
}

// ---- C detection + build ----

// linkStrategy is one candidate set of compiler/linker flags to try, in
// order, when looking for a working FFTW3 installation. Static linking is
// tried first because it sidesteps a very common Windows/MSYS2 pitfall:
// the import library resolves at link time but the runtime DLL
// (libfftw3-3.dll) isn't on PATH, so the binary builds fine and then
// fails to even start.
type linkStrategy struct {
	name string
	args []string // extra args inserted between the source file and -lm
}

var linkStrategies = []linkStrategy{
	{"static, default paths", []string{"-Wl,-Bstatic", "-lfftw3", "-Wl,-Bdynamic"}},
	{"dynamic, default paths", []string{"-lfftw3"}},
	{"static, Homebrew (Apple Silicon)", []string{"-I/opt/homebrew/include", "-L/opt/homebrew/lib", "-Wl,-Bstatic", "-lfftw3", "-Wl,-Bdynamic"}},
	{"dynamic, Homebrew (Apple Silicon)", []string{"-I/opt/homebrew/include", "-L/opt/homebrew/lib", "-lfftw3"}},
	{"static, /usr/local", []string{"-I/usr/local/include", "-L/usr/local/lib", "-Wl,-Bstatic", "-lfftw3", "-Wl,-Bdynamic"}},
	{"dynamic, /usr/local", []string{"-I/usr/local/include", "-L/usr/local/lib", "-lfftw3"}},
}

func detectCCompiler() (string, error) {
	for _, name := range []string{"cc", "gcc", "clang"} {
		if path, err := exec.LookPath(name); err == nil {
			return path, nil
		}
	}
	return "", fmt.Errorf("no C compiler found (tried cc, gcc, clang) — install one, e.g. apt install gcc / brew install gcc / pacman -S mingw-w64-ucrt-x86_64-gcc")
}

// buildC finds a working way to compile+link+run bench.c against FFTW3,
// trying each linkStrategy in turn, and returns which one worked.
func buildC(repoRoot, outPath string) (string, error) {
	cc, err := detectCCompiler()
	if err != nil {
		return "", err
	}
	src := filepath.Join(repoRoot, "benchmarks", "c", "bench.c")

	var attempts []string
	for _, strat := range linkStrategies {
		args := []string{src, "-O2", "-o", outPath}
		args = append(args, strat.args...)
		args = append(args, "-lm")

		cmd := exec.Command(cc, args...)
		var stderr bytes.Buffer
		cmd.Stderr = &stderr
		if err := cmd.Run(); err != nil {
			attempts = append(attempts, fmt.Sprintf("%s: compile/link failed: %v: %s", strat.name, err, strings.TrimSpace(stderr.String())))
			continue
		}

		// A successful link doesn't guarantee a runnable binary (e.g. a
		// missing runtime DLL on Windows), so probe it with a trivial,
		// fast invocation before committing to this strategy.
		probe := exec.Command(outPath, "-label=probe", "-warmup=0", "-mintime-ms=1", "4:probe")
		var probeOut, probeErr bytes.Buffer
		probe.Stdout = &probeOut
		probe.Stderr = &probeErr
		if err := probe.Run(); err != nil {
			attempts = append(attempts, fmt.Sprintf("%s: built but failed to run: %v: %s", strat.name, err, strings.TrimSpace(probeErr.String())))
			continue
		}
		return strat.name, nil
	}

	msg := "could not find a working FFTW3 installation for " + cc + ". Install it, e.g.:\n" +
		"  Debian/Ubuntu: sudo apt install libfftw3-dev\n" +
		"  macOS:         brew install fftw\n" +
		"  MSYS2/Windows: pacman -S mingw-w64-ucrt-x86_64-fftw\n" +
		"  vcpkg:         vcpkg install fftw3\n" +
		"Tried:\n  " + strings.Join(attempts, "\n  ")
	return "", fmt.Errorf("%s", msg)
}

// ---- running + parsing ----

func runVariant(binPath string, extraEnv []string, label string, warmup, minMS int) variant {
	args := []string{
		fmt.Sprintf("-label=%s", label),
		fmt.Sprintf("-warmup=%d", warmup),
		fmt.Sprintf("-mintime-ms=%d", minMS),
	}
	args = append(args, sizeArgs()...)

	cmd := exec.Command(binPath, args...)
	if extraEnv != nil {
		cmd.Env = append(os.Environ(), extraEnv...)
	}
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return variant{label: label, skip: fmt.Sprintf("run failed: %v: %s", err, strings.TrimSpace(stderr.String()))}
	}

	meta, rows, err := parseOutput(stdout.String(), label)
	if err != nil {
		return variant{label: label, skip: err.Error()}
	}
	return variant{label: label, meta: meta, rows: rows}
}

func parseOutput(out, label string) (map[string]string, []result, error) {
	lines := strings.Split(strings.TrimSpace(out), "\n")
	meta := map[string]string{}
	var rows []result
	sawHeader := false
	for _, line := range lines {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		if strings.HasPrefix(line, "#") {
			for _, kv := range strings.Split(strings.TrimPrefix(line, "#"), ",") {
				parts := strings.SplitN(kv, "=", 2)
				if len(parts) == 2 {
					meta[parts[0]] = parts[1]
				}
			}
			continue
		}
		if !sawHeader {
			sawHeader = true // first non-# line is the CSV header; skip it
			continue
		}
		fields := strings.Split(line, ",")
		if len(fields) != 7 {
			return nil, nil, fmt.Errorf("unexpected output line from %s: %q", label, line)
		}
		n, err1 := strconv.Atoi(fields[1])
		planNS, err2 := strconv.ParseFloat(fields[3], 64)
		execNS, err3 := strconv.ParseFloat(fields[4], 64)
		iters, err4 := strconv.Atoi(fields[5])
		mbps, err5 := strconv.ParseFloat(fields[6], 64)
		if err1 != nil || err2 != nil || err3 != nil || err4 != nil || err5 != nil {
			return nil, nil, fmt.Errorf("could not parse output line from %s: %q", label, line)
		}
		rows = append(rows, result{
			label: fields[0], n: n, category: fields[2],
			planNS: planNS, execNSOp: execNS, iterations: iters, mbPerSec: mbps,
		})
	}
	if len(rows) == 0 {
		return nil, nil, fmt.Errorf("%s produced no result rows", label)
	}
	return meta, rows, nil
}

func rawFileName(label string) string {
	s := strings.ToLower(label)
	s = strings.NewReplacer(" ", "_", "(", "", ")", "", ",", "").Replace(s)
	return "raw_" + s + ".csv"
}

func writeRawCSV(path string, v variant) {
	var b strings.Builder
	fmt.Fprintln(&b, "label,size,category,plan_ns,exec_ns_per_op,iterations,mb_per_s")
	for _, r := range v.rows {
		fmt.Fprintf(&b, "%s,%d,%s,%.0f,%.1f,%d,%.2f\n", r.label, r.n, r.category, r.planNS, r.execNSOp, r.iterations, r.mbPerSec)
	}
	_ = os.WriteFile(path, []byte(b.String()), 0o644)
}

// ---- report rendering ----

func humanNS(ns float64) string {
	switch {
	case ns >= 1e9:
		return fmt.Sprintf("%.2f s", ns/1e9)
	case ns >= 1e6:
		return fmt.Sprintf("%.2f ms", ns/1e6)
	case ns >= 1e3:
		return fmt.Sprintf("%.2f µs", ns/1e3)
	default:
		return fmt.Sprintf("%.0f ns", ns)
	}
}

func cpuModel() string {
	switch runtime.GOOS {
	case "windows":
		out, err := exec.Command("powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name").Output()
		if err == nil {
			return strings.TrimSpace(string(out))
		}
	case "linux":
		out, err := exec.Command("sh", "-c", "grep -m1 'model name' /proc/cpuinfo | cut -d: -f2").Output()
		if err == nil && strings.TrimSpace(string(out)) != "" {
			return strings.TrimSpace(string(out))
		}
	case "darwin":
		out, err := exec.Command("sysctl", "-n", "machdep.cpu.brand_string").Output()
		if err == nil {
			return strings.TrimSpace(string(out))
		}
	}
	return "unknown"
}

func ccVersion() string {
	cc, err := detectCCompiler()
	if err != nil {
		return "not found"
	}
	out, err := exec.Command(cc, "--version").Output()
	if err != nil {
		return cc + " (version unknown)"
	}
	firstLine := strings.SplitN(strings.TrimSpace(string(out)), "\n", 2)[0]
	return firstLine
}

func renderReport(variants []variant, warmup, minMS int) string {
	var b strings.Builder

	fmt.Fprintln(&b, "# gofftw vs FFTW3 benchmark report")
	fmt.Fprintln(&b)
	fmt.Fprintf(&b, "Generated %s by `go run ./benchmarks`.\n\n", time.Now().Format("2006-01-02 15:04:05 MST"))

	fmt.Fprintln(&b, "## Environment")
	fmt.Fprintln(&b)
	fmt.Fprintf(&b, "- OS/Arch: %s/%s\n", runtime.GOOS, runtime.GOARCH)
	fmt.Fprintf(&b, "- CPU: %s (%d logical CPUs)\n", cpuModel(), runtime.NumCPU())
	fmt.Fprintf(&b, "- Go: %s\n", runtime.Version())
	fmt.Fprintf(&b, "- C compiler: %s\n", ccVersion())
	for _, v := range variants {
		if v.meta != nil && v.meta["fftw_version"] != "" {
			fmt.Fprintf(&b, "- FFTW3: %s\n", v.meta["fftw_version"])
		}
	}
	fmt.Fprintf(&b, "- Warmup iterations: %d, minimum timed-loop duration per size: %d ms\n", warmup, minMS)
	fmt.Fprintln(&b)

	fmt.Fprintln(&b, "## Methodology and caveats")
	fmt.Fprintln(&b)
	fmt.Fprintln(&b, "- **Fairness of the planner:** FFTW is run with `FFTW_ESTIMATE` (heuristic")
	fmt.Fprintln(&b, "  planning, no runtime measurement), matching gofftw's own no-wisdom design —")
	fmt.Fprintln(&b, "  `FFTW_MEASURE`/`FFTW_PATIENT` would trade much slower plan creation for")
	fmt.Fprintln(&b, "  faster execution and wouldn't be a like-for-like comparison.")
	fmt.Fprintln(&b, "- **Single-threaded:** both sides run single-threaded. gofftw auto-parallelizes")
	fmt.Fprintln(&b, "  1-D transforms ≥ 2¹⁷ and all 2-D/N-D transforms across `GOMAXPROCS`; FFTW here")
	fmt.Fprintln(&b, "  is not linked against `fftw3_threads`/`fftw3_omp`. This isolates per-core")
	fmt.Fprintln(&b, "  algorithm/codegen efficiency; it understates gofftw's real-world throughput")
	fmt.Fprintln(&b, "  on large transforms, where it uses all cores automatically.")
	fmt.Fprintln(&b, "- **Memory:** each library uses its own idiomatic allocation (C: `fftw_malloc`,")
	fmt.Fprintln(&b, "  SIMD-aligned; Go: a plain slice from `make`), as a real caller would use it.")
	fmt.Fprintln(&b, "- **FFTW's own SIMD:** the FFTW3 build in use has its own internal vectorized")
	fmt.Fprintln(&b, "  codelets (see the version string above); this is not a scalar-vs-SIMD test,")
	fmt.Fprintln(&b, "  it's each library's normal, best-available codepath.")
	fmt.Fprintln(&b, "- **Timing method:** identical hand-rolled harness in both languages — plan")
	fmt.Fprintln(&b, "  once, execute repeatedly on fixed buffers (`warmup` untimed iterations, then")
	fmt.Fprintln(&b, "  timed iterations until at least `mintime-ms` has elapsed). Not `go test -bench`,")
	fmt.Fprintln(&b, "  so both sides are measured the exact same way; see `benchmarks/go/main.go` and")
	fmt.Fprintln(&b, "  `benchmarks/c/bench.c`.")
	fmt.Fprintln(&b, "- **Noise:** single-machine, single-run wall-clock timing is thermally and")
	fmt.Fprintln(&b, "  scheduler sensitive, especially on laptops. Re-run for confidence; treat")
	fmt.Fprintln(&b, "  small (<15%) differences as noise, not signal.")
	fmt.Fprintln(&b, "- **Ratio columns:** `<1.00` means the row's language was faster than C (FFTW3);")
	fmt.Fprintln(&b, "  `>1.00` means it was slower.")
	fmt.Fprintln(&b)

	skipped := false
	for _, v := range variants {
		if v.skip != "" {
			if !skipped {
				fmt.Fprintln(&b, "## Skipped variants")
				fmt.Fprintln(&b)
				skipped = true
			}
			fmt.Fprintf(&b, "- **%s**: %s\n", v.label, v.skip)
		}
	}
	if skipped {
		fmt.Fprintln(&b)
	}

	var have []variant
	for _, v := range variants {
		if v.skip == "" {
			have = append(have, v)
		}
	}
	if len(have) == 0 {
		fmt.Fprintln(&b, "No variants produced results; nothing to report.")
		return b.String()
	}

	cIdx := -1
	for i, v := range have {
		if v.label == "C (FFTW3)" {
			cIdx = i
		}
	}

	fmt.Fprintln(&b, "## Execution time per transform (lower is better)")
	fmt.Fprintln(&b)
	header := "| Size | Category |"
	sep := "|---|---|"
	for _, v := range have {
		header += fmt.Sprintf(" %s ns/op |", v.label)
		sep += "---|"
	}
	if cIdx >= 0 {
		for _, v := range have {
			if v.label == "C (FFTW3)" {
				continue
			}
			header += fmt.Sprintf(" %s / C |", v.label)
			sep += "---|"
		}
	}
	fmt.Fprintln(&b, header)
	fmt.Fprintln(&b, sep)

	byNCat := indexByNCategory(have)
	for _, s := range sizes {
		key := fmt.Sprintf("%d:%s", s.n, s.category)
		row := fmt.Sprintf("| %d | %s |", s.n, s.category)
		var cVal float64
		haveC := false
		for _, v := range have {
			r, ok := byNCat[v.label][key]
			if !ok {
				row += " n/a |"
				continue
			}
			row += fmt.Sprintf(" %s |", humanNS(r.execNSOp))
			if v.label == "C (FFTW3)" {
				cVal, haveC = r.execNSOp, true
			}
		}
		if cIdx >= 0 {
			for _, v := range have {
				if v.label == "C (FFTW3)" {
					continue
				}
				r, ok := byNCat[v.label][key]
				if !ok || !haveC || cVal == 0 {
					row += " n/a |"
					continue
				}
				row += fmt.Sprintf(" %.2f |", r.execNSOp/cVal)
			}
		}
		fmt.Fprintln(&b, row)
	}
	fmt.Fprintln(&b)

	fmt.Fprintln(&b, "## Plan creation time (single call, lower is better)")
	fmt.Fprintln(&b)
	header = "| Size | Category |"
	sep = "|---|---|"
	for _, v := range have {
		header += fmt.Sprintf(" %s |", v.label)
		sep += "---|"
	}
	fmt.Fprintln(&b, header)
	fmt.Fprintln(&b, sep)
	for _, s := range sizes {
		key := fmt.Sprintf("%d:%s", s.n, s.category)
		row := fmt.Sprintf("| %d | %s |", s.n, s.category)
		for _, v := range have {
			r, ok := byNCat[v.label][key]
			if !ok {
				row += " n/a |"
				continue
			}
			row += fmt.Sprintf(" %s |", humanNS(r.planNS))
		}
		fmt.Fprintln(&b, row)
	}
	fmt.Fprintln(&b)

	fmt.Fprintln(&b, "## Throughput (MB/s, higher is better)")
	fmt.Fprintln(&b)
	header = "| Size | Category |"
	sep = "|---|---|"
	for _, v := range have {
		header += fmt.Sprintf(" %s |", v.label)
		sep += "---|"
	}
	fmt.Fprintln(&b, header)
	fmt.Fprintln(&b, sep)
	for _, s := range sizes {
		key := fmt.Sprintf("%d:%s", s.n, s.category)
		row := fmt.Sprintf("| %d | %s |", s.n, s.category)
		for _, v := range have {
			r, ok := byNCat[v.label][key]
			if !ok {
				row += " n/a |"
				continue
			}
			row += fmt.Sprintf(" %.1f |", r.mbPerSec)
		}
		fmt.Fprintln(&b, row)
	}
	fmt.Fprintln(&b)

	fmt.Fprintln(&b, "## Raw data")
	fmt.Fprintln(&b)
	fmt.Fprintln(&b, "Per-variant CSV output is in `benchmarks/results/raw_*.csv`.")
	fmt.Fprintln(&b)

	return b.String()
}

func indexByNCategory(vs []variant) map[string]map[string]result {
	idx := make(map[string]map[string]result, len(vs))
	for _, v := range vs {
		m := make(map[string]result, len(v.rows))
		for _, r := range v.rows {
			m[fmt.Sprintf("%d:%s", r.n, r.category)] = r
		}
		idx[v.label] = m
	}
	return idx
}
