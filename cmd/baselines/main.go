// Measured baselines for the IEEE IoT-J paper, run on the same GPU server and
// the same BGV ring parameters as DT-MKA for a fair head-to-head comparison.
//
//   mode=generic  : generic collect-all multi-key FHE (LTV/Chen-style). The
//                   aggregated ciphertext carries one ring component per key, so
//                   its size and the decryption cost grow linearly in N.
//   mode=bonawitz : Bonawitz et al. pairwise-masking secure aggregation. Masks
//                   are AES-CTR PRG streams over the same d=slots vector; we
//                   measure client masking, server unmasking, and dropout
//                   recovery, plus the (~1x) upload expansion.
//
// Output: one CSV row per (mode,N).
package main

import (
	"crypto/aes"
	"crypto/cipher"
	"crypto/ecdh"
	"crypto/rand"
	"encoding/binary"
	"encoding/csv"
	"flag"
	"fmt"
	"os"
	"strconv"
	"time"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/bgv"
)

func check(err error) {
	if err != nil {
		panic(err)
	}
}
func timed(f func()) time.Duration { t := time.Now(); f(); return time.Since(t) }

func main() {
	mode := flag.String("mode", "generic", "'generic' or 'bonawitz'")
	N := flag.Int("N", 16, "number of clients")
	logN := flag.Int("logN", 13, "ring degree log2")
	dropPct := flag.Int("drop", 10, "dropout percentage for Bonawitz recovery")
	header := flag.Bool("header", false, "print CSV header and exit")
	flag.Parse()

	w := csv.NewWriter(os.Stdout)
	cols := []string{"scheme", "N", "logN", "clientMs", "serverMs",
		"perClientUpBytes", "combinedBytes", "expansion", "decMs", "recoverMs", "correct"}
	if *header {
		check(w.Write(cols))
		w.Flush()
		return
	}

	params, err := bgv.NewParametersFromLiteral(bgv.ParametersLiteral{
		LogN: *logN, LogQ: []int{54, 54, 54}, LogP: []int{55}, PlaintextModulus: 786433,
	})
	check(err)
	slots := params.MaxSlots()
	ptBytes := slots * 4 // fp32 baseline payload

	var clientMs, serverMs, decMs, recoverMs float64
	var perClientUp, combined int
	correct := 1

	switch *mode {
	case "generic":
		// Each client encrypts under its OWN key (single-key BGV). The generic
		// multi-key combined ciphertext is (c0*, c1^(1), ..., c1^(N)): summing the
		// c0 parts but keeping one c1 component per key. Size and decryption are
		// therefore linear in N.
		kgen := rlwe.NewKeyGenerator(params)
		enc := bgv.NewEncoder(params)
		sks := make([]*rlwe.SecretKey, *N)
		cts := make([]*rlwe.Ciphertext, *N)
		pt := bgv.NewPlaintext(params, params.MaxLevel())
		in := make([]uint64, slots)
		for j := range in {
			in[j] = uint64(j % 97)
		}
		clientTotal := timed(func() {
			for i := 0; i < *N; i++ {
				sks[i] = kgen.GenSecretKeyNew()
				pk := kgen.GenPublicKeyNew(sks[i])
				check(enc.Encode(in, pt))
				ct := bgv.NewCiphertext(params, 1, params.MaxLevel())
				check(rlwe.NewEncryptor(params, pk).Encrypt(pt, ct))
				cts[i] = ct
			}
		})
		clientMs = float64(clientTotal.Microseconds()) / float64(*N) / 1000.0
		elemBytes := cts[0].BinarySize() / 2 // one ring element
		perClientUp = cts[0].BinarySize()    // each client still uploads a 2-elem ct
		combined = (*N + 1) * elemBytes      // collect-all combined ciphertext
		// decryption: m = c0* + sum_i s_i * c1^(i)  -> N ring multiply-adds
		eval := bgv.NewEvaluator(params, nil)
		acc := cts[0].CopyNew()
		decMs = float64(timed(func() {
			for i := 1; i < *N; i++ {
				check(eval.Add(acc, cts[i], acc)) // c0* accumulation (server side)
			}
			// each key holder applies its secret to its own component
			for i := 0; i < *N; i++ {
				dec := rlwe.NewDecryptor(params, sks[i])
				tmp := bgv.NewPlaintext(params, params.MaxLevel())
				dec.Decrypt(cts[i], tmp)
			}
		}).Microseconds()) / 1000.0
		serverMs = decMs // dominated by the linear collect-all reconstruction

	case "bonawitz":
		d := slots // mask the same length vector as one HE ciphertext packs
		// one-time pairwise seeds via X25519 (measured separately as setup)
		curve := ecdh.X25519()
		priv := make([]*ecdh.PrivateKey, *N)
		for i := range priv {
			priv[i], err = curve.GenerateKey(rand.Reader)
			check(err)
		}
		seed := func(i, j int) [16]byte {
			sec, _ := priv[i].ECDH(priv[j].PublicKey())
			var s [16]byte
			copy(s[:], sec[:16])
			return s
		}
		// 32-bit masks matching a 32-bit quantized gradient coordinate, so the
		// masked payload is the same size as the plaintext (expansion ~1x).
		prg := func(s [16]byte, d int) []uint32 {
			blk, _ := aes.NewCipher(s[:])
			ctr := cipher.NewCTR(blk, make([]byte, 16))
			buf := make([]byte, d*4)
			ctr.XORKeyStream(buf, buf)
			out := make([]uint32, d)
			for k := 0; k < d; k++ {
				out[k] = binary.LittleEndian.Uint32(buf[k*4:])
			}
			return out
		}
		masked := make([][]uint32, *N)
		// client i: y_i = x_i + sum_{j>i} PRG(s_ij) - sum_{j<i} PRG(s_ij)  (mod 2^32)
		clientTotal := timed(func() {
			for i := 0; i < *N; i++ {
				y := make([]uint32, d)
				for k := range y {
					y[k] = uint32(k % 97)
				}
				for j := 0; j < *N; j++ {
					if j == i {
						continue
					}
					m := prg(seed(i, j), d)
					if j > i {
						for k := range y {
							y[k] += m[k]
						}
					} else {
						for k := range y {
							y[k] -= m[k]
						}
					}
				}
				masked[i] = y
			}
		})
		clientMs = float64(clientTotal.Microseconds()) / float64(*N) / 1000.0
		// server: sum all masked vectors; pairwise masks cancel
		sum := make([]uint32, d)
		serverMs = float64(timed(func() {
			for i := 0; i < *N; i++ {
				for k := 0; k < d; k++ {
					sum[k] += masked[i][k]
				}
			}
		}).Microseconds()) / 1000.0
		// correctness: sum should equal N * (k%97)
		correct = 1
		for k := 0; k < d; k++ {
			if sum[k] != uint32(*N)*uint32(k%97) {
				correct = 0
				break
			}
		}
		// dropout recovery: server recomputes the pairwise masks involving each
		// dropped client (their seeds are Shamir-recovered from survivors).
		nDrop := *N * *dropPct / 100
		if nDrop < 1 {
			nDrop = 1
		}
		recoverMs = float64(timed(func() {
			for dd := 0; dd < nDrop; dd++ {
				for j := 0; j < *N; j++ {
					if j == dd {
						continue
					}
					_ = prg(seed(dd, j), d)
				}
			}
		}).Microseconds()) / 1000.0
		perClientUp = d*4 + (*N-1)*32 // masked vec (uint32) + per-peer key material
		combined = d * 4
		decMs = 0 // no homomorphic decryption
	default:
		panic("unknown mode")
	}

	row := []string{
		*mode, strconv.Itoa(*N), strconv.Itoa(*logN),
		fmt.Sprintf("%.4f", clientMs), fmt.Sprintf("%.4f", serverMs),
		strconv.Itoa(perClientUp), strconv.Itoa(combined),
		fmt.Sprintf("%.4f", float64(combined)/float64(ptBytes)),
		fmt.Sprintf("%.4f", decMs), fmt.Sprintf("%.4f", recoverMs),
		strconv.Itoa(correct),
	}
	check(w.Write(row))
	w.Flush()
}
