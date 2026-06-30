// Adversarial experiment for the anti-isolation guard (IEEE IoT-J paper).
// A decryptor releases its partial-decryption share only if (a) every
// contributor signature over H(ct||round) verifies and (b) the distinct,
// deduplicated contributor set has size >= kappa. We check that the guard
// rejects (i) forged signatures, (ii) duplicated/padded contributor sets used
// to dilute a victim, and (iii) isolation sets below kappa, with 100% detection.
package main

import (
	"crypto/ed25519"
	"crypto/rand"
	"crypto/sha256"
	"encoding/csv"
	"fmt"
	"os"
	"strconv"
)

type contrib struct {
	id     int
	pk     ed25519.PublicKey
	digest [32]byte
	sig    []byte
}

// guard returns true iff the presented contributor set is admissible.
func guard(set []contrib, kappa int) bool {
	seen := map[int]bool{}
	for _, c := range set {
		if !ed25519.Verify(c.pk, c.digest[:], c.sig) {
			return false // forged / invalid signature
		}
		seen[c.id] = true // dedup by identity
	}
	return len(seen) >= kappa // dilution / isolation check
}

func main() {
	N, kappa, trials := 64, 34, 1000 // kappa = N/2+2
	w := csv.NewWriter(os.Stdout)
	w.Write([]string{"attack", "trials", "detected", "detectRate"})

	pks := make([]ed25519.PublicKey, N)
	sks := make([]ed25519.PrivateKey, N)
	dig := make([][32]byte, N)
	for i := 0; i < N; i++ {
		pks[i], sks[i], _ = ed25519.GenerateKey(rand.Reader)
		dig[i] = sha256.Sum256([]byte("ct-" + strconv.Itoa(i) + "-round-0"))
	}
	honest := func() []contrib {
		s := make([]contrib, N)
		for i := 0; i < N; i++ {
			s[i] = contrib{i, pks[i], dig[i], ed25519.Sign(sks[i], dig[i][:])}
		}
		return s
	}

	// Baseline: honest full set must be accepted.
	okAccept := 0
	for t := 0; t < trials; t++ {
		if guard(honest(), kappa) {
			okAccept++
		}
	}

	// Attack 1: forged signature for a victim the server never received.
	det1 := 0
	for t := 0; t < trials; t++ {
		s := honest()
		fakePk, fakeSk, _ := ed25519.GenerateKey(rand.Reader)
		s[0].pk = pks[0]                          // server claims victim 0 contributed
		s[0].sig = ed25519.Sign(fakeSk, dig[0][:]) // but signs with a key it controls
		_ = fakePk
		if !guard(s, kappa) {
			det1++
		}
	}

	// Attack 2: dilution by duplicating one honest contributor to pad the set.
	det2 := 0
	for t := 0; t < trials; t++ {
		s := honest()[:2] // only victim + 1 real contributor
		pad := make([]contrib, 0, N)
		pad = append(pad, s...)
		for len(pad) < N { // pad to look large by repeating contributor 1
			pad = append(pad, s[1])
		}
		if !guard(pad, kappa) {
			det2++
		}
	}

	// Attack 3: isolation -- present a set below kappa to single out the victim.
	det3 := 0
	for t := 0; t < trials; t++ {
		s := honest()[:kappa-1]
		if !guard(s, kappa) {
			det3++
		}
	}

	rate := func(x int) string { return fmt.Sprintf("%.4f", float64(x)/float64(trials)) }
	w.Write([]string{"honest_accept", strconv.Itoa(trials), strconv.Itoa(okAccept), rate(okAccept)})
	w.Write([]string{"forged_signature", strconv.Itoa(trials), strconv.Itoa(det1), rate(det1)})
	w.Write([]string{"dilution_padding", strconv.Itoa(trials), strconv.Itoa(det2), rate(det2)})
	w.Write([]string{"isolation_below_kappa", strconv.Itoa(trials), strconv.Itoa(det3), rate(det3)})
	w.Flush()
}
