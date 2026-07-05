package fft

// maxRadix is the largest prime handled by the generic butterfly. Sizes with
// a prime factor exceeding this are transformed with Bluestein's algorithm.
const maxRadix = 31

var smallPrimes = [...]int{3, 5, 7, 11, 13, 17, 19, 23, 29, 31}

// factorize decomposes n into the radix sequence used by the planner,
// preferring radix 4 over pairs of radix 2. It reports needBluestein if n
// has a prime factor larger than maxRadix.
func factorize(n int) (factors []int, needBluestein bool) {
	for n%4 == 0 {
		factors = append(factors, 4)
		n /= 4
	}
	if n%2 == 0 {
		factors = append(factors, 2)
		n /= 2
	}
	for _, p := range smallPrimes {
		for n%p == 0 {
			factors = append(factors, p)
			n /= p
		}
	}
	if n > 1 {
		return nil, true
	}
	return factors, false
}
