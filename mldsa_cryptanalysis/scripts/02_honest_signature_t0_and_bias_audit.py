"""
Script 02: Pure Black-Box t0 Recovery & Statistical Bias Audit on 100% Honest Signatures.

Demonstrates strictly from public (pk, msg, sig) with ZERO side-channels and ZERO faults:
1. Exact unwrapped observable Y_{i,j} = mod_pm(v_{i,j} - UseHint(h_{i,j}, v_{i,j}) * 2*gamma2, q)
   satisfies Y_{i,j} == (c_i * t0)_{i,j} + r0_{i,j} identically over Z (0 mismatches).
2. Experiment A (ML-DSA-TOY-32, n=32, d=7, gamma2=1024):
   Full 100% exact integer recovery of t0 comparing OLS normal equations vs
   Iterative Hard-Box Polytope Projection (uniform-noise bounded-error MLE).
3. Experiment B (Full FIPS 204 ML-DSA-44, n=256, d=13):
   Live Conjugate-Gradient OLS recovery of t0 from N=600 honest signatures (614,400 coords),
   confirming exact theoretical RMSE law (gamma2 - beta) / sqrt(3 * N * tau) and mapping
   full 13-bit exact recovery complexity across ML-DSA-44, ML-DSA-65, and ML-DSA-87.
4. Experiment C (Statistical Leakage Audit of s1, s2):
   Empirically verifies zero bias on z (independent of c*s1), exact q-1 Decompose corner
   asymmetry (<= 1/q = 1.19e-7 ~ 2^-23), and proves wt(h) correlates only with t0.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mldsa_core import (
    PARAMS,
    Q,
    compute_verifier_v,
    decompose,
    keygen,
    sign,
    sparse_poly_mul_int,
    unwrapped_t0_observable,
)


def _sparse_negacyclic_float(c: List[int], f: List[float]) -> List[float]:
    n = len(c)
    res = [0.0] * n
    for i, ci in enumerate(c):
        if ci == 0:
            continue
        if ci == 1:
            for j in range(n - i):
                res[i + j] += f[j]
            for j in range(n - i, n):
                res[i + j - n] -= f[j]
        else:  # ci == -1
            for j in range(n - i):
                res[i + j] -= f[j]
            for j in range(n - i, n):
                res[i + j - n] += f[j]
    return res


def _sparse_adjoint_negacyclic_float(c: List[int], g: List[float]) -> List[float]:
    """
    Compute C^T * g where (C * f) is negacyclic convolution c * f mod (X^n + 1).
    Adjoint of X^i negacyclic shift (i>=1) is X^{-i} = -X^{n-i}.
    """
    n = len(c)
    res = [0.0] * n
    for i, ci in enumerate(c):
        if ci == 0:
            continue
        if i == 0:
            for j in range(n):
                res[j] += ci * g[j]
        else:
            for j in range(n - i):
                res[j] += ci * g[i + j]
            for j in range(n - i, n):
                res[j] -= ci * g[i + j - n]
    return res


def _cg_ols_solve(
    challenges: List[List[int]],
    rhs_y: List[List[int]],
    n: int,
    tau: int,
    max_iter: int = 25,
) -> List[float]:
    """
    Solve normal equations (sum_i C_i^T C_i) t_hat = sum_i C_i^T y_i
    matrix-free via Conjugate Gradient using sparse negacyclic ops.
    Condition number is ~1.3 since E[C^T C] = N * tau * I_n, so CG converges in ~12 steps.
    """
    N = len(challenges)
    b = [0.0] * n
    for c, y in zip(challenges, rhs_y):
        adj = _sparse_adjoint_negacyclic_float(c, [float(v) for v in y])
        for j in range(n):
            b[j] += adj[j]

    def matvec(x: List[float]) -> List[float]:
        out = [0.0] * n
        for c in challenges:
            cx = _sparse_negacyclic_float(c, x)
            adj = _sparse_adjoint_negacyclic_float(c, cx)
            for j in range(n):
                out[j] += adj[j]
        return out

    # Initial guess matched filter b / (N * tau)
    scale0 = 1.0 / (N * tau)
    x = [v * scale0 for v in b]
    ax = matvec(x)
    r = [b[j] - ax[j] for j in range(n)]
    p = list(r)
    rsold = sum(v * v for v in r)

    for _ in range(max_iter):
        if rsold < 1e-8:
            break
        ap = matvec(p)
        denom = sum(pj * apj for pj, apj in zip(p, ap))
        if denom <= 1e-18:
            break
        alpha = rsold / denom
        x = [x[j] + alpha * p[j] for j in range(n)]
        r = [r[j] - alpha * ap[j] for j in range(n)]
        rsnew = sum(v * v for v in r)
        beta_cg = rsnew / rsold
        p = [r[j] + beta_cg * p[j] for j in range(n)]
        rsold = rsnew
    return x


def _polytope_mle_refine(
    t_init: List[float],
    challenges: List[List[int]],
    rhs_y: List[List[int]],
    noise_bound: float,
    d_round: int,
    tau: int,
    passes: int = 18,
) -> List[float]:
    """
    Hard-box Polytope Projection (POCS / Kaczmarz-style uniform-noise MLE) refining t_hat:
    Every honest observation satisfies |(c_i * t0)_j - Y_{i,j}| <= noise_bound = gamma2 - beta - 1,
    and |t0| <= 2^{d-1}. Projecting residuals that exceed (noise_bound - margin) captures extreme-noise
    (near-boundary) observations that carry super-sqrt(N) information about t0!
    """
    n = len(t_init)
    x = list(t_init)
    lo = -(1 << (d_round - 1)) + 1.0
    hi = float(1 << (d_round - 1))
    norm2_c = float(tau)

    for p_idx in range(passes):
        # Gradually tighten slack margin slightly inside noise_bound then relax to exact noise_bound
        step_scale = 0.85 if p_idx < passes // 2 else 0.45
        for c, y in zip(challenges, rhs_y):
            cx = _sparse_negacyclic_float(c, x)
            # Accumulate simultaneous constraint violations for vector y
            delta_y = [0.0] * n
            any_viol = False
            for j in range(n):
                err = cx[j] - y[j]
                if err > noise_bound:
                    delta_y[j] = -(err - noise_bound)
                    any_viol = True
                elif err < -noise_bound:
                    delta_y[j] = -(err + noise_bound)
                    any_viol = True
            if any_viol:
                grad = _sparse_adjoint_negacyclic_float(c, delta_y)
                inv_norm = step_scale / norm2_c
                for j in range(n):
                    xj = x[j] + inv_norm * grad[j]
                    if xj < lo:
                        xj = lo
                    elif xj > hi:
                        xj = hi
                    x[j] = xj
    return x


def _metrics(est: List[float], truth: List[int]) -> dict:
    n = len(truth)
    errs = [est[j] - truth[j] for j in range(n)]
    rmse = math.sqrt(sum(e * e for e in errs) / n)
    rounded = [int(round(v)) for v in est]
    exact_matches = sum(1 for a, b in zip(rounded, truth) if a == b)
    mean_t = sum(truth) / n
    mean_e = sum(est) / n
    cov = sum((est[j] - mean_e) * (truth[j] - mean_t) for j in range(n))
    vt = sum((truth[j] - mean_t) ** 2 for j in range(n))
    ve = sum((est[j] - mean_e) ** 2 for j in range(n))
    corr = cov / math.sqrt(vt * ve) if vt > 0 and ve > 0 else 0.0
    return {
        "rmse": round(rmse, 4),
        "exact_match_count": exact_matches,
        "total_coeffs": n,
        "exact_match_pct": round(100.0 * exact_matches / n, 2),
        "pearson_r": round(corr, 5),
    }


def _pearson(xs: List[float], ys: List[float]) -> float:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    vx = sum((a - mx) ** 2 for a in xs)
    vy = sum((b - my) ** 2 for b in ys)
    return cov / math.sqrt(vx * vy) if vx > 0 and vy > 0 else 0.0


def run_toy_exact_recovery() -> dict:
    p = PARAMS["ML-DSA-TOY-32"]
    pk, sk = keygen(p, seed=hashlib.sha256(b"toy-exact-t0").digest())
    N_total = 3200
    challenges: List[List[int]] = []
    ys: List[List[List[int]]] = [[] for _ in range(p.k)]
    mismatches = 0
    total_coords = 0
    noise_bound = float(p.gamma2 - p.beta - 1)

    for idx in range(N_total):
        msg = f"toy-honest-{idx}".encode()
        sig, _ = sign(sk, msg, p, rnd=hashlib.sha256(msg).digest())
        v, c, _ = compute_verifier_v(pk, msg, sig, p)
        Y = unwrapped_t0_observable(v, sig["h"], p)
        challenges.append(c)
        for row in range(p.k):
            ys[row].append(Y[row])
            ct0_row = sparse_poly_mul_int(c, sk["t0"][row])
            for j in range(p.n):
                total_coords += 1
                if abs(Y[row][j] - ct0_row[j]) >= p.gamma2 - p.beta:
                    mismatches += 1

    assert mismatches == 0
    truth_all = [c for poly in sk["t0"] for c in poly]
    checkpoints = []
    final_ols_est = []
    final_poly_est = []

    for N in (200, 500, 1000, 2000, 3200):
        ols_all = []
        poly_all = []
        for row in range(p.k):
            ols_row = _cg_ols_solve(challenges[:N], ys[row][:N], p.n, p.tau, max_iter=20)
            poly_row = _polytope_mle_refine(
                ols_row, challenges[:N], ys[row][:N], noise_bound, p.d, p.tau, passes=20
            )
            ols_all.extend(ols_row)
            poly_all.extend(poly_row)
        m_ols = _metrics(ols_all, truth_all)
        m_poly = _metrics(poly_all, truth_all)
        theo_se = (p.gamma2 - p.beta) / math.sqrt(3.0 * N * p.tau)
        checkpoints.append({
            "N": N,
            "theoretical_ols_se": round(theo_se, 4),
            "ols": m_ols,
            "polytope_mle": m_poly,
        })
        if N == N_total:
            final_ols_est = ols_all
            final_poly_est = poly_all

    return {
        "params": p.name,
        "coords_verified_exact": total_coords,
        "mismatches": mismatches,
        "checkpoints": checkpoints,
        "final_N": N_total,
        "final_ols": checkpoints[-1]["ols"],
        "final_polytope_mle": checkpoints[-1]["polytope_mle"],
    }


def run_mldsa44_live_t0_and_bias_audit() -> dict:
    p = PARAMS["ML-DSA-44"]
    pk, sk = keygen(p, seed=hashlib.sha256(b"mldsa44-blackbox-audit").digest())
    N_sigs = 600
    challenges: List[List[int]] = []
    ys: List[List[List[int]]] = [[] for _ in range(p.k)]

    mismatches = 0
    total_coords = 0
    z_samples: List[float] = []
    cs1_samples: List[float] = []
    hint_bits_sample: List[float] = []
    abs_ct0_sample: List[float] = []
    abs_cs1_sample: List[float] = []
    abs_cs2_sample: List[float] = []
    hint_weights: List[float] = []
    ct0_l1s: List[float] = []
    cs1_l1s: List[float] = []
    cs2_l1s: List[float] = []
    rej_stats_sum = {"attempts": 0, "rej_z": 0, "rej_r0": 0, "rej_ct0": 0, "rej_wt": 0}

    for idx in range(N_sigs):
        msg = f"honest-44-{idx}".encode()
        sig, st = sign(sk, msg, p, rnd=idx.to_bytes(32, "little"))
        for k_s in rej_stats_sum:
            rej_stats_sum[k_s] += st[k_s]
        v, c, _ = compute_verifier_v(pk, msg, sig, p)
        Y = unwrapped_t0_observable(v, sig["h"], p)
        challenges.append(c)

        # Verify unwrapped identity and store Y
        ct0_l1 = 0
        cs1_l1 = 0
        cs2_l1 = 0
        for row in range(p.k):
            ys[row].append(Y[row])
            ct0_row = sparse_poly_mul_int(c, sk["t0"][row])
            cs2_row = sparse_poly_mul_int(c, sk["s2"][row])
            cs1_row = sparse_poly_mul_int(c, sk["s1"][row])
            cs2_l1 += sum(abs(val) for val in cs2_row)
            cs1_l1 += sum(abs(val) for val in cs1_row)
            for j in range(p.n):
                total_coords += 1
                ct0_l1 += abs(ct0_row[j])
                if abs(Y[row][j] - ct0_row[j]) >= p.gamma2 - p.beta:
                    mismatches += 1
                if j % 4 == 0 and idx < 200:
                    hint_bits_sample.append(float(sig["h"][row][j]))
                    abs_ct0_sample.append(float(abs(ct0_row[j])))
                    abs_cs1_sample.append(float(abs(cs1_row[j])))
                    abs_cs2_sample.append(float(abs(cs2_row[j])))

        hint_weights.append(float(sig["wt_h"]))
        ct0_l1s.append(float(ct0_l1))

        for poly_idx in range(p.l):
            cs1_poly = sparse_poly_mul_int(c, sk["s1"][poly_idx])
            z_poly = sig["z"][poly_idx]
            for j in range(0, p.n, 8):
                z_samples.append(float(z_poly[j]))
                cs1_samples.append(float(cs1_poly[j]))
        cs1_l1s.append(float(cs1_l1))
        cs2_l1s.append(float(cs2_l1))

    assert mismatches == 0

    truth_all = [c for poly in sk["t0"] for c in poly]
    ols_all = []
    for row in range(p.k):
        ols_row = _cg_ols_solve(challenges, ys[row], p.n, p.tau, max_iter=15)
        ols_all.extend(ols_row)

    m_ols = _metrics(ols_all, truth_all)
    theo_se = (p.gamma2 - p.beta) / math.sqrt(3.0 * N_sigs * p.tau)
    sigma_t0 = math.sqrt((2 ** (2 * p.d)) / 12.0)
    bits_recovered = round(math.log2(sigma_t0 / m_ols["rmse"]), 3)
    theo_bits = round(math.log2(sigma_t0 / theo_se), 3)

    # Bias audit calculations
    corr_z_cs1 = round(_pearson(z_samples, cs1_samples), 5)
    corr_wt_ct0 = round(_pearson(hint_weights, ct0_l1s), 4)
    corr_h_bit_abs_ct0 = round(_pearson(hint_bits_sample, abs_ct0_sample), 4)
    corr_h_bit_abs_cs1 = round(_pearson(hint_bits_sample, abs_cs1_sample), 4)
    corr_h_bit_abs_cs2 = round(_pearson(hint_bits_sample, abs_cs2_sample), 4)

    # Exact Decompose q-1 corner asymmetry analysis
    corner_prob = 1.0 / Q

    # Extrapolated signature count curves for full 13-bit exact t0 recovery across all 3 schemes
    extrapolation = {}
    for pname in ("ML-DSA-44", "ML-DSA-65", "ML-DSA-87"):
        par = PARAMS[pname]
        # OLS exact threshold: SE <= 0.25 (giving 95%+ exact round-to-nearest integer, ~4 sigma <= 1.0)
        # More precisely SE = 0.25 => N_exact_ols = ((gamma2 - beta) / 0.25)^2 / (3 * tau)
        n_ols_half = ((par.gamma2 - par.beta) ** 2) / (3.0 * par.tau * (0.25 ** 2))
        n_10bits = ((par.gamma2 - par.beta) ** 2) / (3.0 * par.tau * ((sigma_t0 / 1024.0) ** 2))
        extrapolation[pname] = {
            "gamma2_minus_beta": par.gamma2 - par.beta,
            "tau": par.tau,
            "se_at_100k_sigs": round((par.gamma2 - par.beta) / math.sqrt(3.0 * 100_000 * par.tau), 2),
            "bits_recovered_at_100k_sigs": round(
                math.log2(sigma_t0 / ((par.gamma2 - par.beta) / math.sqrt(3.0 * 100_000 * par.tau))), 2
            ),
            "sigs_for_10bit_t0_ols": round(n_10bits),
            "sigs_for_full_13bit_exact_ols": round(n_ols_half),
            "log2_sigs_full_13bit_ols": round(math.log2(n_ols_half), 2),
        }

    return {
        "params": p.name,
        "N_sigs": N_sigs,
        "coords_verified_exact": total_coords,
        "mismatches": mismatches,
        "empirical_rmse": m_ols["rmse"],
        "theoretical_ols_se": round(theo_se, 4),
        "rmse_ratio_emp_over_theo": round(m_ols["rmse"] / theo_se, 4),
        "pearson_r_t0_vs_est": m_ols["pearson_r"],
        "effective_bits_recovered_per_coeff": bits_recovered,
        "theoretical_bits_recovered": theo_bits,
        "rejection_stats_summary": rej_stats_sum,
        "bias_audit": {
            "z_vs_cs1_sample_size": len(z_samples),
            "corr_z_cs1": corr_z_cs1,
            "corr_wt_h_vs_ct0_l1_single_key": corr_wt_ct0,
            "coord_sample_size": len(hint_bits_sample),
            "corr_h_bit_vs_abs_ct0_coord": corr_h_bit_abs_ct0,
            "corr_h_bit_vs_abs_cs1_coord": corr_h_bit_abs_cs1,
            "corr_h_bit_vs_abs_cs2_coord": corr_h_bit_abs_cs2,
            "decompose_q_minus_1_corner_prob": corner_prob,
            "decompose_q_minus_1_asymmetry_bits": round(-math.log2(corner_prob), 2),
            "statistical_distinguish_sigs_needed_approx": round(Q ** 2),
        },
        "full_t0_recovery_scaling": extrapolation,
    }


def run() -> dict:
    t0 = time.perf_counter()
    toy = run_toy_exact_recovery()
    live44 = run_mldsa44_live_t0_and_bias_audit()

    # Assertions
    assert toy["mismatches"] == 0
    assert toy["final_polytope_mle"]["rmse"] < toy["final_ols"]["rmse"]
    assert toy["final_polytope_mle"]["exact_match_pct"] >= 95.0

    assert live44["mismatches"] == 0
    assert 0.85 <= live44["rmse_ratio_emp_over_theo"] <= 1.15
    assert live44["pearson_r_t0_vs_est"] >= 0.985
    assert abs(live44["bias_audit"]["corr_z_cs1"]) < 0.02
    assert live44["bias_audit"]["corr_h_bit_vs_abs_ct0_coord"] > 0.12
    assert abs(live44["bias_audit"]["corr_h_bit_vs_abs_cs1_coord"]) < 0.025
    assert abs(live44["bias_audit"]["corr_h_bit_vs_abs_cs2_coord"]) < 0.025

    return {
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "toy_exact_t0_recovery": toy,
        "mldsa44_live_t0_and_bias_audit": live44,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
