// Benchmark harness for the lightweight threshold multi-key homomorphic
// aggregation scheme for federated learning (IEEE IoT-J paper).
//
// Implements, on top of Lattigo v6 multiparty (t-out-of-N threshold BGV):
//   - collective (CRS) public-key generation  -> joint encryption key
//   - per-client encryption of a quantized gradient vector
//   - server-side homomorphic aggregation (additions only, depth 0)
//   - drop-robust (tau-of-N) threshold decryption  (async: any tau online)
//   - anti-isolation guard: Ed25519-signed contributor set + dilution check
//
// Outputs a single CSV row per (N,tau,logN) configuration.
package main

import (
	"crypto/ed25519"
	"crypto/rand"
	"crypto/sha256"
	"encoding/csv"
	"flag"
	"fmt"
	"os"
	"strconv"
	"time"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/multiparty"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/schemes/bgv"
	"github.com/tuneinsight/lattigo/v6/utils/sampling"
)

func check(err error) {
	if err != nil {
		panic(err)
	}
}

func timed(f func()) time.Duration {
	t := time.Now()
	f()
	return time.Since(t)
}

type party struct {
	multiparty.Combiner
	sk       *rlwe.SecretKey
	tsk      multiparty.ShamirSecretShare
	shamirPt multiparty.ShamirPublicPoint
	signSk   ed25519.PrivateKey
	signPk   ed25519.PublicKey
	input    []uint64
}

func shamirPts(P []party) []multiparty.ShamirPublicPoint {
	pts := make([]multiparty.ShamirPublicPoint, len(P))
	for i := range P {
		pts[i] = P[i].shamirPt
	}
	return pts
}

func main() {
	N := flag.Int("N", 16, "number of clients")
	tau := flag.Int("tau", 0, "decryption threshold (online decryptors); default ceil(N/2)+1")
	logN := flag.Int("logN", 13, "ring degree log2")
	smudge := flag.Float64("smudge", 1.21e24, "decryption noise-flooding sigma (~2^80: >=44-bit statistical flooding over the secret-dependent noise even at N=1024)")
	tBits := flag.Int("tbits", 0, "unused placeholder")
	kappa := flag.Int("kappa", 0, "anti-isolation min contributor-set size; default N")
	mode := flag.String("mode", "threshold", "'threshold' (tau-of-N Shamir, drop-robust) or 'additive' (N-of-N, cheap setup for large-N per-round scaling)")
	header := flag.Bool("header", false, "print CSV header and exit")
	_ = tBits

	flag.Parse()
	useThreshold := *mode == "threshold"

	w := csv.NewWriter(os.Stdout)
	cols := []string{"N", "tau", "logN", "ptmod", "ctBytes", "ptBytes", "expansion",
		"pkShareBytes", "cksShareBytes", "shamirShareBytes",
		"keygenMs", "ckgMs", "encMsPerClient", "aggMs",
		"signMsPerClient", "verifyMs", "cksPartyMsPer", "cksAggUnitUs", "decMs",
		"naiveDecCloudMs", "treeDecDepth", "correct"}
	if *header {
		check(w.Write(cols))
		w.Flush()
		return
	}

	if *tau == 0 {
		*tau = *N/2 + 1
	}
	if *kappa == 0 {
		*kappa = *N
	}
	if *tau > *N {
		*tau = *N
	}
	if !useThreshold {
		*tau = *N // N-of-N
	}

	// ---- Parameters: depth-0 additive BGV, no relin/galois needed. ----
	// Plaintext modulus: NTT prime t = 3*2^18+1 = 786433, t ≡ 1 mod 2^logN
	// so batching works for logN<=17; holds aggregate sums up to ~786k.
	ptMod := uint64(786433)
	// Three 54-bit limbs => log2(q) ~ 162, which is <=128-bit RLWE-secure at
	// n=2^13 (HE-standard bound ~218), and leaves a large noise budget so that a
	// security-grade smudging term (sigma ~ 2^80) still decrypts correctly.
	params, err := bgv.NewParametersFromLiteral(bgv.ParametersLiteral{
		LogN:             *logN,
		LogQ:             []int{54, 54, 54},
		LogP:             []int{55},
		PlaintextModulus: ptMod,
	})
	check(err)

	crs, err := sampling.NewKeyedPRNG([]byte("mkfl-iot-crs"))
	check(err)

	// ---- Create parties, secret keys, signing keys, quantized inputs. ----
	kgen := rlwe.NewKeyGenerator(params)
	P := make([]party, *N)
	slots := params.MaxSlots()
	// expected aggregate (mod t), computed in the clear for the correctness check
	expected := make([]uint64, slots)
	for i := range P {
		P[i].shamirPt = multiparty.ShamirPublicPoint(i + 1)
		P[i].sk = kgen.GenSecretKeyNew()
		pk, sk, err := ed25519.GenerateKey(rand.Reader)
		check(err)
		P[i].signPk, P[i].signSk = pk, sk
		P[i].input = make([]uint64, slots)
		for j := range P[i].input {
			v := uint64((i*7 + j*3) % 97) // small deterministic "gradient"
			P[i].input[j] = v
			expected[j] = (expected[j] + v) % ptMod
		}
	}
	if useThreshold {
		pts := shamirPts(P)
		for i := range P {
			P[i].Combiner = multiparty.NewCombiner(params, P[i].shamirPt, pts, *tau)
		}
	}

	// addSK returns party p's additive share of the joint secret over the active
	// set: in threshold mode via Shamir/Lagrange (Combiner), in N-of-N mode the
	// party's own secret key (the joint secret is the sum of all sk_i).
	addSK := func(p *party, active []party) *rlwe.SecretKey {
		if !useThreshold {
			return p.sk
		}
		sk := rlwe.NewSecretKey(params)
		check(p.Combiner.GenAdditiveShare(shamirPts(active), p.shamirPt, p.tsk, sk))
		return sk
	}

	// ===== Phase 1: threshold secret-key generation (t-out-of-N). =====
	// Streamed to keep memory O(N) instead of O(N^2). Skipped in N-of-N mode.
	thr := multiparty.NewThresholdizer(params.Parameters)
	keygenMs := time.Duration(0)
	if useThreshold {
		for i := range P {
			P[i].tsk = thr.AllocateThresholdSecretShare()
		}
		keygenMs = timed(func() {
			tmp := thr.AllocateThresholdSecretShare()
			for i := range P {
				pol, err := thr.GenShamirPolynomial(*tau, P[i].sk)
				check(err)
				for j := range P {
					thr.GenShamirSecretShare(P[j].shamirPt, pol, &tmp)
					check(thr.AggregateShares(P[j].tsk, tmp, &P[j].tsk))
				}
			}
		})
	}

	// ===== Phase 2: collective public key (CRS joint key). =====
	// Only tau parties need be online; use the first tau.
	online := P[:*tau]
	ckg := multiparty.NewPublicKeyGenProtocol(params)
	ckgCrp := ckg.SampleCRP(crs)
	pk := rlwe.NewPublicKey(params)
	var pkShareBytes int
	ckgMs := timed(func() {
		combined := ckg.AllocateShare()
		share := ckg.AllocateShare()
		for i := range online {
			tskAdd := addSK(&online[i], online)
			ckg.GenShare(tskAdd, ckgCrp, &share)
			ckg.AggregateShares(share, combined, &combined)
		}
		ckg.GenPublicKey(combined, ckgCrp, pk)
		pkShareBytes = share.BinarySize()
	})

	// ===== Phase 3: per-client encryption of quantized gradients. =====
	encoder := bgv.NewEncoder(params)
	encryptor := rlwe.NewEncryptor(params, pk)
	encInputs := make([]*rlwe.Ciphertext, *N)
	pt := bgv.NewPlaintext(params, params.MaxLevel())
	encTotal := timed(func() {
		for i := range P {
			check(encoder.Encode(P[i].input, pt))
			ct := bgv.NewCiphertext(params, 1, params.MaxLevel())
			check(encryptor.Encrypt(pt, ct))
			encInputs[i] = ct
		}
	})
	encMsPerClient := float64(encTotal.Microseconds()) / float64(*N) / 1000.0
	ctBytes := encInputs[0].BinarySize()
	ptBytes := slots * 4 // baseline: fp32 gradient coordinate per slot

	// ===== Phase 4: anti-isolation guard. =====
	// Each client signs H(ct_i || round). Server presents the contributor set;
	// honest decryptors verify all signatures and that |set| >= kappa before
	// releasing a decryption share (so a malicious server cannot isolate a victim).
	round := []byte("round-0")
	digests := make([][32]byte, *N)
	for i := range P {
		b, err := encInputs[i].MarshalBinary()
		check(err)
		digests[i] = sha256.Sum256(append(b, round...))
	}
	sigs := make([][]byte, *N)
	signTotal := timed(func() {
		for i := range P {
			sigs[i] = ed25519.Sign(P[i].signSk, digests[i][:])
		}
	})
	signMsPerClient := float64(signTotal.Microseconds()) / float64(*N) / 1000.0
	verifyMs := float64(timed(func() {
		ok := 0
		for i := range P {
			if ed25519.Verify(P[i].signPk, digests[i][:], sigs[i]) {
				ok++
			}
		}
		if ok < *kappa {
			panic("anti-isolation: contributor set below kappa")
		}
	}).Microseconds()) / 1000.0

	// ===== Phase 5: server-side homomorphic aggregation (additions). =====
	eval := bgv.NewEvaluator(params, nil)
	agg := encInputs[0].CopyNew()
	aggMs := float64(timed(func() {
		for i := 1; i < *N; i++ {
			check(eval.Add(agg, encInputs[i], agg))
		}
	}).Microseconds()) / 1000.0

	// ===== Phase 6: drop-robust threshold decryption (tau online). =====
	cks, err := multiparty.NewKeySwitchProtocol(params, ring.DiscreteGaussian{Sigma: *smudge, Bound: 6 * *smudge})
	check(err)
	zero := rlwe.NewSecretKey(params)
	dec := online            // the tau online decryptors (active set)
	rec := dec[0]            // receiver completes decryption
	participants := dec[1:]  // tau-1 others key-switch the result to "zero"
	decPts := shamirPts(dec) // active Shamir points for additive-share reconstruction
	cksShare := cks.AllocateShare(params.MaxLevel())
	cksCombined := cks.AllocateShare(params.MaxLevel())
	shares := make([]multiparty.KeySwitchShare, len(participants))
	cksPartyTotal := timed(func() {
		for i := range participants {
			shares[i] = cks.AllocateShare(params.MaxLevel())
			tskAdd := addSK(&participants[i], dec)
			cks.GenShare(tskAdd, zero, agg, &shares[i])
		}
	})
	nShare := len(participants)
	if nShare < 1 {
		nShare = 1
	}
	cksPartyMsPer := float64(cksPartyTotal.Microseconds()) / float64(nShare) / 1000.0
	cksShareBytes := cksShare.BinarySize()

	// Measure the unit cost of a single share aggregation (used to compare the
	// naive star topology vs the tree topology for the server's reconstruction).
	const unitReps = 16
	unitTotal := timed(func() {
		for r := 0; r < unitReps; r++ {
			cks.AggregateShares(shares[0], shares[len(participants)-1], &cksCombined)
		}
	})
	cksAggUnitUs := float64(unitTotal.Microseconds()) / float64(unitReps)

	ctOut := bgv.NewCiphertext(params, 1, params.MaxLevel())
	decMs := float64(timed(func() {
		// combine the participants' shares (work the aggregator does)
		cksCombined = cks.AllocateShare(params.MaxLevel())
		for i := range shares {
			check(cks.AggregateShares(shares[i], cksCombined, &cksCombined))
		}
		cks.KeySwitch(agg, cksCombined, ctOut)
	}).Microseconds()) / 1000.0

	// naive star: (tau-1) sequential aggregations at one server
	naiveDecCloudMs := cksAggUnitUs * float64(nShare) / 1000.0
	// tree: critical path is ceil(log2(tau-1)) aggregation rounds
	treeDepth := 0
	for x := 1; x < len(participants); x *= 2 {
		treeDepth++
	}

	// final receiver decryption + correctness check
	_ = decPts
	skRec := addSK(&rec, dec)
	decryptor := rlwe.NewDecryptor(params, skRec)
	ptRes := bgv.NewPlaintext(params, params.MaxLevel())
	decryptor.Decrypt(ctOut, ptRes)
	res := make([]uint64, slots)
	check(encoder.Decode(ptRes, res))
	correct := 1
	for j := 0; j < slots; j++ {
		if res[j] != expected[j] {
			correct = 0
			break
		}
	}

	shamirShareBytes := P[0].tsk.BinarySize()

	row := []string{
		strconv.Itoa(*N), strconv.Itoa(*tau), strconv.Itoa(*logN), strconv.FormatUint(ptMod, 10),
		strconv.Itoa(ctBytes), strconv.Itoa(ptBytes),
		fmt.Sprintf("%.4f", float64(ctBytes)/float64(ptBytes)),
		strconv.Itoa(pkShareBytes), strconv.Itoa(cksShareBytes), strconv.Itoa(shamirShareBytes),
		fmt.Sprintf("%.3f", float64(keygenMs.Microseconds())/1000.0),
		fmt.Sprintf("%.3f", float64(ckgMs.Microseconds())/1000.0),
		fmt.Sprintf("%.4f", encMsPerClient),
		fmt.Sprintf("%.4f", aggMs),
		fmt.Sprintf("%.4f", signMsPerClient),
		fmt.Sprintf("%.4f", verifyMs),
		fmt.Sprintf("%.4f", cksPartyMsPer),
		fmt.Sprintf("%.3f", cksAggUnitUs),
		fmt.Sprintf("%.4f", decMs),
		fmt.Sprintf("%.4f", naiveDecCloudMs),
		strconv.Itoa(treeDepth),
		strconv.Itoa(correct),
	}
	check(w.Write(row))
	w.Flush()
}
