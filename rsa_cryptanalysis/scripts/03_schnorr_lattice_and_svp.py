"""
Script 03: Schnorr's Prime-Logarithm Lattice, Minkowski Volume-Smoothness Barrier,
and Formal Theorem Audit of lattices/ Papers 1-4.

Covers:
1. Empirical Schnorr prime-logarithm CVP / Kannan-SVP factoring lattice + exact
   integer LLL + multi-trial randomized diagonal scaling across semiprimes of
   24, 32, 40, 48, 64, 96, and 128 bits, measuring |u - vN| size and
   p_n-smooth relation yield decay vs. modulus bit-length.
2. Exact analytical & numerical proof of the Minkowski Volume-Smoothness Barrier
   across 64b -> 2048b: even an O(1) exact SVP/CVP oracle only guarantees
   |u - vN| with Dickman parameter
     u(N, n) >= ln(N)/((n+1)*ln(p_n)) + n/2 - O(n/ln n) >= Omega(sqrt(ln N / ln ln N)),
   forcing smooth-relation collection back to L_N[1/2], strictly slower than
   GNFS L_N[1/3, (64/9)^(1/3)].
3. Complete theorem-by-theorem audit of lattices/PaperDefs/P01.lean..P04.lean
   (and P01/Cases.lean) refuting the Nov 2026 "AI broke RSA-2048" rumor.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(ROOT_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import rsa_core


def first_n_primes(n: int) -> List[int]:
    """Return the first `n` rational primes in ascending order."""
    primes: List[int] = []
    cand = 2
    while len(primes) < n:
        is_p = True
        for p in primes:
            if p * p > cand:
                break
            if cand % p == 0:
                is_p = False
                break
        if is_p:
            primes.append(cand)
        cand += 1 if cand == 2 else 2
    return primes


def is_smooth(val: int, factor_base: Sequence[int]) -> bool:
    """Return True iff |val| factors completely over `factor_base`."""
    x = abs(val)
    if x == 0:
        return True
    for p in factor_base:
        while x % p == 0:
            x //= p
    return x == 1


def build_dickman_table(u_max: float = 40.0, step: float = 0.005) -> Tuple[List[float], float]:
    """
    Tabulate Dickman's rho(u) on [0, u_max] via direct positive trapezoidal
    integration of u*rho(u) = int_{u-1}^u rho(t) dt (zero cancellation error).
    """
    n_steps = int(round(u_max / step)) + 1
    one_steps = int(round(1.0 / step))
    rho = [0.0] * n_steps
    for i in range(n_steps):
        u = i * step
        if u <= 1.0 + 1e-12:
            rho[i] = 1.0
        elif u <= 2.0 + 1e-12:
            rho[i] = 1.0 - math.log(u)
        else:
            pos_sum = (
                0.5 * rho[i - one_steps]
                + sum(rho[i - one_steps + 1 : i])
                + 0.5 * rho[i - 1]
            )
            rho[i] = (step * pos_sum) / (u - 0.5 * step)
    return rho, step


def dickman_rho(u: float, table: Tuple[List[float], float]) -> float:
    """Evaluate Dickman's rho(u) using linear interpolation on `table` or De Bruijn asymptotic."""
    if u <= 0.0:
        return 1.0
    if u <= 1.0:
        return 1.0
    if u <= 2.0:
        return 1.0 - math.log(u)
    rho_tbl, step = table
    idx = int(u / step)
    if idx + 1 < len(rho_tbl):
        frac = (u - idx * step) / step
        return rho_tbl[idx] * (1.0 - frac) + rho_tbl[idx + 1] * frac
    # Asymptotic fallback for very large u > u_max
    ln_u = math.log(u)
    ln_ln_u = math.log(ln_u)
    return math.exp(-u * (ln_u + ln_ln_u - 1.0 + (ln_ln_u - 1.0) / ln_u))


def run_schnorr_lattice_experiments(
    primes: Sequence[int],
    dickman_tbl: Tuple[List[float], float],
) -> Dict[str, object]:
    """
    Run Schnorr's prime-logarithm Kannan-SVP factoring lattice + exact integer LLL
    with multi-trial randomized diagonal scaling across 24b..128b semiprimes.
    """
    rng = random.Random(42)

    # (bits, factor_base_size n, trials)
    # Factor base grows modestly with modulus bit-length; runtime stays ~2-4s.
    configs = [
        (24, 15, 45),
        (32, 20, 45),
        (40, 24, 40),
        (48, 28, 35),
        (64, 24, 30),
        (96, 26, 25),
        (128, 28, 20),
    ]

    records = []
    lll_verified_count = 0
    lll_checked_count = 0

    for bits, n, trials in configs:
        kp = rsa_core.generate_rsa_keypair(bits=bits, seed=42 + bits)
        assert kp.n.bit_length() == bits and kp.p * kp.q == kp.n
        N = kp.n
        fb = list(primes[:n])
        p_n = fb[-1]
        ln_N = rsa_core.ln_int(N)
        ln_pn = math.log(p_n)

        unique_pairs = set()
        smooth_pairs = set()
        trial_best_bits: List[int] = []
        best_diff: Optional[int] = None
        best_u_emp: Optional[float] = None

        for tr in range(trials):
            # Randomized precision matched to lattice dimension & modulus bit-length
            if bits <= 48:
                prec_bits = rng.randint(max(14, bits - 5), bits + 5)
            else:
                prec_bits = rng.randint(max(18, int(1.1 * n)), max(24, int(2.2 * n)))
            K = 1 << prec_bits

            perm = list(range(1, n + 1))
            rng.shuffle(perm)
            w = [max(1, int(round(perm[i] * rng.uniform(0.5, 1.5)))) for i in range(n)]
            M_k = max(1, int(round(sum(w) / (2 * n))))

            # Kannan-SVP basis of rank (n+1) in Z^(n+2)
            B: List[List[int]] = [[0] * (n + 2) for _ in range(n + 1)]
            for i in range(n):
                B[i][i] = w[i]
                B[i][n + 1] = int(round(K * math.log(fb[i])))
            B[n][n] = M_k
            B[n][n + 1] = int(round(K * ln_N))

            R = rsa_core.lll_reduce_exact(B, delta=Fraction(99, 100))
            if tr == 0:
                ok_lll, _ = rsa_core.verify_lll_reduced(R, delta=Fraction(99, 100))
                lll_checked_count += 1
                if ok_lll:
                    lll_verified_count += 1

            tr_best: Optional[int] = None
            for row in R:
                if row[n] % M_k != 0:
                    continue
                z = -row[n] // M_k
                if abs(z) != 1:
                    continue
                sgn = 1 if z == 1 else -1
                exps = [(sgn * row[i]) // w[i] for i in range(n)]
                sum_ln = sum(abs(e_i) * math.log(fb[i]) for i, e_i in enumerate(exps))
                if sum_ln >= 500.0:
                    continue
                u_val = 1
                v_val = 1
                for i, e_i in enumerate(exps):
                    if e_i > 0:
                        u_val *= fb[i] ** e_i
                    elif e_i < 0:
                        v_val *= fb[i] ** (-e_i)
                diff = abs(u_val - v_val * N)
                if diff <= 0:
                    continue
                unique_pairs.add((u_val, v_val))
                db = diff.bit_length()
                if tr_best is None or db < tr_best:
                    tr_best = db
                if best_diff is None or diff < best_diff:
                    best_diff = diff
                    best_u_emp = math.log(diff) / ln_pn
                if is_smooth(diff, fb):
                    smooth_pairs.add((u_val, v_val))
            if tr_best is not None:
                trial_best_bits.append(tr_best)

        assert best_diff is not None and best_u_emp is not None
        med_best_bits = sorted(trial_best_bits)[len(trial_best_bits) // 2]
        cand_count = max(1, len(unique_pairs))
        smooth_count = len(smooth_pairs)
        yield_per_cand = smooth_count / cand_count
        yield_per_trial = smooth_count / trials
        theo_rho_at_best = dickman_rho(best_u_emp, dickman_tbl)

        records.append(
            {
                "bits": bits,
                "factor_base_size_n": n,
                "p_n": p_n,
                "trials": trials,
                "unique_candidates": len(unique_pairs),
                "unique_smooth_relations": smooth_count,
                "smooth_yield_per_candidate": round(yield_per_cand, 6),
                "smooth_yield_per_trial": round(yield_per_trial, 6),
                "best_diff_bits": best_diff.bit_length(),
                "median_trial_best_bits": med_best_bits,
                "empirical_dickman_u": round(best_u_emp, 4),
                "dickman_rho_at_best_u": float(f"{theo_rho_at_best:.4e}"),
                "ratio_best_diff_bits_to_N_bits": round(best_diff.bit_length() / bits, 4),
            }
        )

    return {
        "lll_verified_samples": f"{lll_verified_count}/{lll_checked_count}",
        "all_lll_verified": lll_verified_count == lll_checked_count,
        "semiprime_experiments": records,
    }


def evaluate_minkowski_barrier(
    primes: Sequence[int],
    dickman_tbl: Tuple[List[float], float],
) -> Dict[str, object]:
    """
    Prove and numerically evaluate across 64b -> 2048b the Minkowski
    Volume-Smoothness Barrier for Schnorr's factoring lattice.

    Derivation summary:
    For any (n+1)-dimensional factoring lattice L encoding prime-log combinations
    u = prod_{e_i>0} p_i^{e_i}, v = prod_{e_i<0} p_i^{-e_i}, and approximation
    error delta = sum e_i ln p_i - ln N:
      1. det(L) = K * ln(N) * prod_{i=1}^n w_i; choosing precision K ~ N / ln(N)
         to force N * |delta| down to Minkowski scale det(L)^{1/(n+1)} gives
         ln(N * |delta|) >= ln(N)/(n+1) + O(ln ln N).
      2. For nontrivial balanced relations with |e_i| = O(1), the denominator
         v = prod_{e_i<0} p_i^{-e_i} has ln(v) >= (1/2) * sum_{i=1}^n ln(p_i) - O(n).
         (Note: forcing |e_i| <= 1 across only n primes restricts to 3^n pairs,
         making N*|delta| >> N^{1/(n+1)} when n << ln N; thus combining both
         terms is an optimistic lower bound on |u - vN|.)
      3. By Stirling's bound on prod_{i=1}^n p_i >= n!:
         sum_{i=1}^n ln p_i = n ln n + n ln ln n - n + o(n) = n ln p_n - O(n),
         so ln|u - vN| / ln p_n gives Dickman parameter
         u(N, n) >= ln(N)/((n+1)*ln(p_n)) + (1/2)*(sum_{i=1}^n ln p_i)/ln(p_n)
                 >= ln(N)/((n+1)*ln(p_n)) + n/2 - O(n / ln n).
      4. Minimizing over n sets n* ~ 2 * sqrt(ln N / ln ln N), yielding
         u(N, n*) = Omega(sqrt(ln N / ln ln N)), and smooth-relation probability
         rho(u) ~ u^{-u} = exp(-Theta(sqrt(ln N * ln ln N))) = 1 / L_N[1/2],
         strictly slower than GNFS L_N[1/3, (64/9)^(1/3)].
    """
    prefix_sum_ln = [0.0]
    for p in primes:
        prefix_sum_ln.append(prefix_sum_ln[-1] + math.log(p))

    bit_lengths = [64, 128, 256, 512, 768, 896, 1024, 1536, 2048]
    gnfs_c = (64.0 / 9.0) ** (1.0 / 3.0)
    evaluations = []

    for bits in bit_lengths:
        ln_N = bits * math.log(2.0)
        ln_ln_N = math.log(ln_N)
        asymp_scale = math.sqrt(ln_N / ln_ln_N)

        best_exact = None
        for n in range(3, len(primes)):
            ln_pn = math.log(primes[n - 1])
            term_det = ln_N / ((n + 1) * ln_pn)
            term_prod_exact = 0.5 * prefix_sum_ln[n] / ln_pn
            u_exact = term_det + term_prod_exact
            # Stirling lower bound: sum_{i=1}^n ln p_i >= ln(n!) >= n ln n - n + 0.5 ln(2*pi*n)
            ln_n_fact = n * math.log(n) - n + 0.5 * math.log(2.0 * math.pi * n)
            u_stirling = term_det + 0.5 * ln_n_fact / ln_pn
            if best_exact is None or u_exact < best_exact[0]:
                best_exact = (u_exact, n, primes[n - 1], term_det, term_prod_exact, u_stirling)

        assert best_exact is not None
        u_opt, n_opt, pn_opt, t_det, t_prod, u_stirl = best_exact
        rho_opt = dickman_rho(u_opt, dickman_tbl)
        log2_inv_rho = -math.log2(rho_opt) if rho_opt > 0.0 else float("inf")
        # Relation collection requires ~n_opt smooth relations; each takes >= 1/rho(u) oracle calls
        log2_min_oracle_calls = log2_inv_rho + math.log2(n_opt)

        # L_N[1/2, 1] vs GNFS L_N[1/3, (64/9)^(1/3)] in log2
        log2_L_half = math.sqrt(ln_N * ln_ln_N) / math.log(2.0)
        log2_L_gnfs = (gnfs_c * (ln_N ** (1.0 / 3.0)) * (ln_ln_N ** (2.0 / 3.0))) / math.log(2.0)

        evaluations.append(
            {
                "bits": bits,
                "ln_N": round(ln_N, 3),
                "optimal_dim_n": n_opt,
                "p_n": pn_opt,
                "det_term_lnN_over_np1_lnpn": round(t_det, 4),
                "prime_prod_term_half_theta_over_lnpn": round(t_prod, 4),
                "u_minkowski_exact_primes": round(u_opt, 4),
                "u_stirling_lower_bound": round(u_stirl, 4),
                "sqrt_lnN_over_lnlnN": round(asymp_scale, 4),
                "ratio_u_to_sqrt_lnN_over_lnlnN": round(u_opt / asymp_scale, 4),
                "dickman_rho_at_u_opt": float(f"{rho_opt:.4e}"),
                "log2_inv_rho_per_trial": round(log2_inv_rho, 2),
                "log2_min_svp_oracle_calls_for_n_rels": round(log2_min_oracle_calls, 2),
                "log2_L_half_asymptotic": round(log2_L_half, 2),
                "log2_L_third_gnfs": round(log2_L_gnfs, 2),
                "schnorr_slower_than_gnfs_bits": round(log2_L_half - log2_L_gnfs, 2),
            }
        )

    proof_steps = [
        "1. Lattice determinant: In Schnorr's (n+1)-dimensional prime-logarithm lattice L with diagonal weights w_i and scaling K on ln(p_i), ln(N), det(L) = K * ln(N) * prod_{i=1}^n w_i.",
        "2. Approximation error vs. denominator trade-off: Any relation u = prod_{e_i>0} p_i^{e_i}, v = prod_{e_i<0} p_i^{-e_i} satisfies |u - vN| = v*N*|exp(delta) - 1| ~ v*N*|delta|, where delta = sum_{i=1}^n e_i*ln(p_i) - ln(N). Scaling K ~ N/ln(N) sets det(L)^{1/(n+1)} ~ N^{1/(n+1)} * (prod w_i)^{1/(n+1)}, yielding N*|delta| >= N^{1/(n+1)} (or ln(N*|delta|) >= ln(N)/(n+1)).",
        "3. Stirling bound on prod_{i=1}^n p_i: For balanced nontrivial vectors with |e_i| = O(1), ln(v) >= (1/2) * sum_{i=1}^n ln(p_i) - O(n). By p_i >= i and PNT (p_i ~ i ln i), sum_{i=1}^n ln(p_i) >= ln(n!) = n ln n - n + O(ln n), and more tightly sum_{i=1}^n ln(p_i) = n ln p_n - n + o(n).",
        "4. Dickman parameter lower bound: Dividing ln|u - vN| >= ln(N)/(n+1) + (1/2)*sum_{i=1}^n ln(p_i) by ln(p_n) gives u(N, n) >= ln(N)/((n+1)*ln(p_n)) + n/2 - O(n / ln n).",
        "5. Subexponential L_N[1/2] barrier: Balancing the two terms minimizes u(N, n) at n* = Theta(sqrt(ln N / ln ln N)), giving u(N, n*) = Omega(sqrt(ln N / ln ln N)). By Dickman's rho(u) = u^{-(1+o(1))u}, the relation yield 1/rho(u) = exp(Theta(sqrt(ln N * ln ln N))) = L_N[1/2], strictly slower than GNFS L_N[1/3, (64/9)^(1/3)] even with an O(1) exact SVP/CVP oracle.",
    ]

    return {
        "gnfs_constant_c": round(gnfs_c, 6),
        "proof_steps": proof_steps,
        "barrier_evaluations_64b_to_2048b": evaluations,
    }


def build_theorem_audit() -> Dict[str, object]:
    """
    Document the exact theorem audit of lattices/ Papers 1-4 (README.md,
    PaperDefs/P01.lean..P04.lean, and P01/Cases.lean) explaining why the
    Nov 2026 'AI broke RSA-2048' rumor is mathematically false.
    """
    return {
        "rumor_origin_and_misconception": (
            "In lattices/README.md, the authors note that the four lattice papers were "
            "discovered by an internal research Claude model and formalized in Lean 4 by AI models. "
            "Public commentary conflated 'AI discovered/formalized quasi-polynomial quantum lattice "
            "algorithms (Paper 1)' with 'AI broke RSA-2048 via Schnorr's lattice factoring'."
        ),
        "papers_audited": [
            {
                "paper": "Paper 1: Galactic quasi-polynomial quantum algorithms for integral and module lattices",
                "lean_files": [
                    "lattices/PaperDefs/P01.lean",
                    "lattices/PaperDefs/P01/Cases.lean",
                    "lattices/PaperDefs/P01/PartOne.lean",
                    "lattices/PaperDefs/P01/PartTwo.lean",
                    "lattices/PaperDefs/P01/PartThree.lean",
                    "lattices/PaperDefs/P01/PartFour.lean",
                    "lattices/PaperDefs/P01/PartFive.lean",
                ],
                "formalized_theorems": {
                    "PartOne": "Theorem_1_1 (Z^m orthonormal basis), Theorem_1_4a..d & Corollary_1_5 (short dual set <= 12m, decoding <= 1/2, dual Gaussian sampler) in quantum time m^(4 log m + 4 log log 4m) * beta^C.",
                    "PartTwo": "Theorem_9_1, Theorem_C, Abstract_moduleLWE (quantum search Module-LWE in time 2^(C (k^2 log n + k^4)^2) * beta^C for bounded rank k <= log^O(1) n, large powers of two n, and all-but-2^(-n/(240*rank)) matrices A); Theorem_Da/Db/D_NTRU (Module-SIS & densest rank-1 submodule in NTRU).",
                    "Cases_lean": "MLKEMLike.KeyRecoveryInFamiliesTheorem requires n >= 2^29 (MessageRecovery requires n >= 2^30); MLDSALike.KeyRecoveryInFamiliesTheorem requires n >= 2^30 and q >= 32736*n (standard FIPS 203/204 use n = 256).",
                    "PartThree_to_Five": "Theorem_14_1, Theorem_25_1 (canonical filtrations over E_N), Theorem_26_1/26_3 (list decoding radius 1, ideal lattices Galois over totally real subfield), Theorem_31_1/31_5/31_7 (orthogonal decompositions & isometries on modules/Barnes-Wall lattices).",
                },
                "why_irrelevant_to_rsa2048": [
                    "Quantum word-RAM algorithms, NOT classical AI/RL basis search.",
                    "Galactic quasi-polynomial runtime (m^(4 log m + 4 log log 4m), 2^(c rank^8 log^2 n)) — lattices/README.md explicitly states 'the algorithms are not practical for the parameter sets of ML-KEM and ML-DSA' (thresholds n >= 2^29..2^30 vs standard n = 256).",
                    "Applies to integral lattices (rotations of Z^m, short dual vectors <= 12m), power-of-two cyclotomic modules, or Galois ideal lattices — NOT general worst-case SVP on Schnorr's prime-logarithm factoring lattice, and even an O(1) SVP oracle cannot bypass the L_N[1/2] Minkowski barrier.",
                ],
            },
            {
                "paper": "Paper 2: Approximate search SVP reduces to SIS and SIVP and, quantumly, to LWE and GapSVP",
                "lean_files": ["lattices/PaperDefs/P02.lean"],
                "formalized_theorems": {
                    "Theorem_A_Abstract_SIS": "Classical worst-case reduction from SVP_gamma, SIVP_gamma, SMP_gamma, SAP_gamma, CVP_gamma to SIS_(n,m,q,beta) with gamma = C * beta * sqrt(n * log(n*m/delta)).",
                    "Theorem_B_Abstract_random_lattices": "Classical reduction from SIVP (factor C*sqrt(n)*g) and SVP (factor C*n^(3/2)*sqrt(log(n/delta))*g^2) to Hermite-SVP within g on random lattices (Haar-random up to 2^(-4n) by Proposition_13_5).",
                    "Theorem_C_Abstract_LWE": "Quantum reduction from SVP within C*n*sqrt(log(n*m*ln(2/alpha)/delta))/alpha to search/decision LWE_(k,m,q,alpha) with alpha*q >= 2*sqrt(n), n <= k.",
                    "Corollary_18_2_Abstract_GapSVP": "Quantum reduction from SVP within O_c(n^(3/2)*sqrt(log n)*gamma) to GapSVP_gamma in rank m+1 = O_c(n).",
                },
                "why_irrelevant_to_rsa2048": [
                    "Purely worst-case-to-average-case complexity reductions between lattice problems (SVP <= SIS / LWE / GapSVP / random HSVP); gives NO algorithm to solve SVP, LWE, or integer factoring.",
                    "Approximation factors are polynomial (O~(n) to O~(n^(3/2))/alpha), whereas Schnorr factoring requires O(1)-SVP and still hits L_N[1/2].",
                ],
            },
            {
                "paper": "Paper 3: A converse of the dual attack, and a quantum equivalence of SIVP and LWE at small noise rates",
                "lean_files": ["lattices/PaperDefs/P03.lean"],
                "formalized_theorems": {
                    "Theorem_A_Abstract_converse": "Quantum equivalence between distinguishing Gaussian noise mod L at width tau and finding short dual vectors of norm O~(sqrt(n))/tau.",
                    "Abstract_Regev": "IND-CPA security of Regev's encryption rests quantumly on search CVP within O~(n^(3/2) ln^4 n).",
                    "Theorem_B_C_20_1": "Quantum equivalence of LWE_(k,m,q,alpha) and SIVP within 2^((1+-eps)*theta*n) at small noise rates, where theta = log^2(1/alpha)/(4*k*log q).",
                    "Theorem_21_2_Corollary_21_3": "Conditional result: any linear-in-gates reduction improving the SVP/SIVP exponent (theta < 2 or theta < 1/2) implies QuasiPolynomialTime quantum algorithms for SVP/SIVP.",
                },
                "why_irrelevant_to_rsa2048": [
                    "Structural quantum reductions and equivalences linking LWE, SIVP, SVP, and Regev PKE.",
                    "Contains zero factoring algorithms and zero classical or AI/RL lattice solvers.",
                ],
            },
            {
                "paper": "Paper 4: Public-key encryption from GapSVP within O~(n), classically: an adaptive reduction to decision LWE in dimension kn with exponential modulus",
                "lean_files": ["lattices/PaperDefs/P04.lean"],
                "formalized_theorems": {
                    "Theorem_1_2_1_3": "Classical adaptive reduction from GapSVP within O~(k*n*alpha^(-1/k)) and nd_min within O~(k*sqrt(n)*alpha^(-1/k)) to decision LWE_(kn,m,q,alpha) with q >= 2^(n/2)/alpha.",
                    "Corollary_1_4a_1_4b": "Regev's encryption in dimension kn with modulus 2^n is IND-CPA secure against classical PPT adversaries assuming GapSVP is hard within n^(1+1/k+o(1)) (fixed k) or n*(ln n)^(3/2+delta) (k = Theta(ln n / ln ln n)).",
                    "Corollary_8_3_Abstract_polynomialModuli": "Decision LWE in dimension Theta(n^2 ln n / ln ln n) with polynomial moduli is classically at least as hard as GapSVP within n*(ln n)^(3/2+delta).",
                },
                "why_irrelevant_to_rsa2048": [
                    "A classical security / hardness proof establishing that breaking Regev PKE or polynomial-modulus LWE is at least as hard as worst-case O~(n)-GapSVP.",
                    "Proves cryptographic hardness rather than attacking any cryptosystem; completely unrelated to integer factorization or RSA-2048.",
                ],
            },
        ],
        "four_independent_barriers_against_rumor": [
            "1. Problem mismatch: Papers 1-4 study lattice problems (Module-LWE, Module-SIS, NTRU, GapSVP, SIVP, LIP), not integer factorization.",
            "2. Model & scale mismatch: Paper 1's algorithms are quantum (not classical AI) with galactic quasi-polynomial complexity requiring n >= 2^29..2^30 for ML-KEM/ML-DSA families.",
            "3. Direction of reductions: Papers 2-4 are complexity reductions and classical hardness proofs (Paper 4 proves LWE/Regev IND-CPA security from GapSVP), not attacks.",
            "4. Fundamental Schnorr barrier: Even if an O(1) exact SVP/CVP oracle existed, Minkowski's determinant bound + Stirling's bound on prod p_i force Schnorr's smooth-relation yield to L_N[1/2] (2^146.4 asymptotic / >= 2^104.5 oracle calls at RSA-2048), strictly slower than GNFS L_N[1/3].",
        ],
    }


def run() -> dict:
    """Execute Script 03 analyses and return deterministic structured results."""
    t_start = time.time()
    random.seed(42)
    np.random.seed(42)

    primes = first_n_primes(200)
    dickman_tbl = build_dickman_table(u_max=40.0, step=0.005)

    # Sanity-check Dickman rho(2) = 1 - ln(2)
    rho2 = dickman_rho(2.0, dickman_tbl)
    assert abs(rho2 - (1.0 - math.log(2.0))) < 1e-9

    emp = run_schnorr_lattice_experiments(primes, dickman_tbl)
    barrier = evaluate_minkowski_barrier(primes, dickman_tbl)
    audit = build_theorem_audit()

    # Check quantitative assertions on barrier across 512b -> 2048b
    evals = barrier["barrier_evaluations_64b_to_2048b"]
    for row in evals:
        if row["bits"] >= 512:
            assert row["log2_L_half_asymptotic"] > row["log2_L_third_gnfs"]

    elapsed = round(time.time() - t_start, 3)

    return {
        "script": "03_schnorr_lattice_and_svp.py",
        "status": "PASSED",
        "elapsed_seconds": elapsed,
        "seed": 42,
        "empirical_schnorr_lll": emp,
        "minkowski_volume_smoothness_barrier": barrier,
        "lattices_papers_1_to_4_audit": audit,
    }


def main() -> None:
    results_dir = os.path.join(ROOT_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)
    out_path = os.path.join(results_dir, "03_schnorr_lattice_and_svp.json")

    res = run()
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    evals = res["minkowski_volume_smoothness_barrier"]["barrier_evaluations_64b_to_2048b"]
    r2048 = [r for r in evals if r["bits"] == 2048][0]
    emp_rows = res["empirical_schnorr_lll"]["semiprime_experiments"]
    print(
        f"[03_schnorr_lattice_and_svp] {res['status']} in {res['elapsed_seconds']}s | "
        f"LLL verified: {res['empirical_schnorr_lll']['lll_verified_samples']} | "
        f"24b smooth={emp_rows[0]['unique_smooth_relations']}, 128b smooth={emp_rows[-1]['unique_smooth_relations']} | "
        f"RSA-2048 barrier: n*={r2048['optimal_dim_n']}, u_min={r2048['u_minkowski_exact_primes']}, "
        f"L1/2=2^{r2048['log2_L_half_asymptotic']} vs GNFS=2^{r2048['log2_L_third_gnfs']}"
    )


if __name__ == "__main__":
    main()
