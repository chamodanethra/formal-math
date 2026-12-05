"""
Script 04: Implementation Invariant Collapse & Defensive Conformance Verification.

Strictly scoped to mathematical invariant-collapse proofs, SNR scaling laws, distribution-bias
audits, and Wycheproof-style negative conformance testing on our reference FIPS 204 model:
1. Invariant 1 (Nonce Freshness & Hedged Mode): algebraic invertibility of challenge
   differences delta_c in R_q (~99.997%) and hedged ExpandMask collision checks.
2. Invariant 2 (Mask Independence — Bernstein 2026 "AABBCC" Rank Collapse): exact F_q rank
   collapse of difference equations over n=32 and n=256 when y_{2j} = y_{2j+1}, plus a
   defensive ExpandMask health self-test.
3. Invariant 3 (Constant-Time Masking / Side-Channel SNR Scaling): empirical verification
   of 4^b SNR amplification and sample-complexity collapse across b in {0, 1, 2, 4, 8} leaked MSBs.
4. Invariant 4 (Mandatory Rejection Sampling): empirical rejection breakdown & boundary-bias
   correlation on non-rejected outputs violating ||z||_inf < gamma1 - beta.
5. Invariant 5 (Strict Canonical Hint Decoding for SUF-CMA): 5-class Wycheproof-style
   negative test suite comparing strict FIPS 204 Algorithm 21 vs permissive decoding.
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
    expand_mask,
    keygen,
    ntt,
    pack_hints,
    sample_in_ball,
    sign,
    sparse_poly_mul_int,
    verify,
)


def _pearson(xs: List[float], ys: List[float]) -> float:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    vx = sum((a - mx) ** 2 for a in xs)
    vy = sum((b - my) ** 2 for b in ys)
    return cov / math.sqrt(vx * vy) if vx > 0 and vy > 0 else 0.0


def _negacyclic_matrix(c: List[int], q: int = Q) -> List[List[int]]:
    """Build exact n x n negacyclic multiplication matrix C mod q such that (C * f)[r] == (c * f)[r]."""
    n = len(c)
    mat = [[0] * n for _ in range(n)]
    for i, ci in enumerate(c):
        if ci == 0:
            continue
        for j in range(n):
            if i + j < n:
                mat[i + j][j] = (mat[i + j][j] + ci) % q
            else:
                mat[i + j - n][j] = (mat[i + j - n][j] - ci) % q
    return mat


def _gfq_rank(rows: List[List[int]], ncols: int, q: int = Q) -> int:
    """Exact rank over F_q via sparse-friendly Gaussian elimination."""
    A = [list(r) for r in rows]
    nrows = len(A)
    rank = 0
    for col in range(ncols):
        pivot = -1
        for r in range(rank, nrows):
            if A[r][col] != 0:
                pivot = r
                break
        if pivot == -1:
            continue
        if pivot != rank:
            A[rank], A[pivot] = A[pivot], A[rank]
        inv_p = pow(A[rank][col], q - 2, q)
        piv_row = A[rank]
        if inv_p != 1:
            for c_idx in range(col, ncols):
                piv_row[c_idx] = (piv_row[c_idx] * inv_p) % q
        for r in range(rank + 1, nrows):
            factor = A[r][col]
            if factor != 0:
                row_r = A[r]
                for c_idx in range(col, ncols):
                    if piv_row[c_idx] != 0:
                        row_r[c_idx] = (row_r[c_idx] - factor * piv_row[c_idx]) % q
        rank += 1
        if rank == ncols:
            break
    return rank


def audit_nonce_freshness_and_invertibility() -> dict:
    p = PARAMS["ML-DSA-44"]
    n_pairs = 500
    invertible = 0
    for idx in range(n_pairs):
        c1 = sample_in_ball(hashlib.sha256(f"inv1-{idx}".encode()).digest(), p.tau, p.n)
        c2 = sample_in_ball(hashlib.sha256(f"inv2-{idx}".encode()).digest(), p.tau, p.n)
        dc = [(a - b) % Q for a, b in zip(c1, c2)]
        dc_hat = ntt(dc)
        if 0 not in dc_hat:
            invertible += 1

    # Defensive hedged ExpandMask uniqueness verification
    _, sk = keygen(p, seed=hashlib.sha256(b"hedged-test").digest())
    masks_hedged = set()
    masks_zero_rng_diff_msg = set()
    for idx in range(30):
        mu_same = hashlib.shake_256(sk["tr"] + b"same-msg").digest(64)
        rnd_i = hashlib.sha256(f"rnd-{idx}".encode()).digest()
        rho_pp_h = hashlib.shake_256(sk["K"] + rnd_i + mu_same).digest(64)
        masks_hedged.add(tuple(expand_mask(rho_pp_h, 0, p)[0]))

        mu_diff = hashlib.shake_256(sk["tr"] + f"msg-{idx}".encode()).digest(64)
        rho_pp_d = hashlib.shake_256(sk["K"] + bytes(32) + mu_diff).digest(64)
        masks_zero_rng_diff_msg.add(tuple(expand_mask(rho_pp_d, 0, p)[0]))

    return {
        "challenge_pairs_tested": n_pairs,
        "delta_c_invertible_count": invertible,
        "delta_c_invertible_pct": round(100.0 * invertible / n_pairs, 3),
        "theoretical_invertible_pct": round(100.0 * ((1.0 - 1.0 / Q) ** p.n), 5),
        "hedged_unique_masks_30": len(masks_hedged),
        "zero_rng_distinct_msg_unique_masks_30": len(masks_zero_rng_diff_msg),
    }


def audit_expand_mask_health(y_vec: List[List[int]]) -> Tuple[bool, dict]:
    """Defensive self-test catching pair-repetition ('AABBCC') and low-entropy mask defects."""
    adj_eq = 0
    pairs = 0
    xs, ys = [], []
    for poly in y_vec:
        for j in range(0, len(poly), 2):
            pairs += 1
            if poly[j] == poly[j + 1]:
                adj_eq += 1
            xs.append(float(poly[j]))
            ys.append(float(poly[j + 1]))
    adj_rate = adj_eq / pairs
    lag1_corr = abs(_pearson(xs, ys))
    healthy = (adj_rate < 0.05) and (lag1_corr < 0.20)
    return healthy, {"adj_pair_eq_rate": round(adj_rate, 4), "lag1_abs_corr": round(lag1_corr, 4)}


def audit_aabbcc_rank_collapse() -> dict:
    rank_results = {}
    for pname in ("ML-DSA-TOY-32", "ML-DSA-44"):
        p = PARAMS[pname]
        rows: List[List[int]] = []
        ranks_by_m = {}
        for m in (1, 2, 3):
            c = sample_in_ball(hashlib.sha256(f"aabbcc-{pname}-{m}".encode()).digest(), p.tau, p.n)
            mat = _negacyclic_matrix(c, Q)
            for j in range(0, p.n, 2):
                diff_row = [(mat[j][col] - mat[j + 1][col]) % Q for col in range(p.n)]
                rows.append(diff_row)
            ranks_by_m[f"m_{m}"] = {
                "equations": len(rows),
                "unknowns_per_poly": p.n,
                "exact_fq_rank": _gfq_rank(rows, p.n, Q),
            }
        rank_results[pname] = ranks_by_m

    # Self-test validation on 50 compliant vs 50 defective ExpandMask outputs (ML-DSA-44)
    p44 = PARAMS["ML-DSA-44"]
    fp = 0
    fn = 0
    for idx in range(50):
        rho_pp = hashlib.sha512(f"health-{idx}".encode()).digest()
        y_ok = expand_mask(rho_pp, idx * 4, p44)
        ok_flag, _ = audit_expand_mask_health(y_ok)
        if not ok_flag:
            fp += 1
        y_bad = [[poly[j & ~1] for j in range(p44.n)] for poly in y_ok]  # AABBCC pair repeat
        bad_flag, _ = audit_expand_mask_health(y_bad)
        if bad_flag:
            fn += 1

    return {
        "rank_collapse_by_dimension": rank_results,
        "defensive_expand_mask_self_test": {
            "compliant_tested": 50,
            "false_positives": fp,
            "aabbcc_buggy_tested": 50,
            "false_negatives": fn,
            "detection_rate_pct": round(100.0 * (50 - fn) / 50.0, 2),
        },
    }


def audit_side_channel_snr_and_rejection() -> dict:
    p = PARAMS["ML-DSA-44"]
    pk, sk = keygen(p, seed=hashlib.sha256(b"inv3-inv4-seed").digest())

    N_sigs = 400
    honest_stats = {"attempts": 0, "rej_z": 0, "rej_r0": 0, "rej_ct0": 0, "rej_wt": 0}
    z_honest_s: List[float] = []
    cs1_honest_s: List[float] = []

    # Collect (y_true_sample, z_sample, cs1_sample) on honest sigs for exact MSB leak SNR law
    y_true_s: List[int] = []
    for idx in range(N_sigs):
        msg = f"hon-inv-{idx}".encode()
        sig, st = sign(sk, msg, p, rnd=idx.to_bytes(32, "little"))
        for k_s in honest_stats:
            honest_stats[k_s] += st[k_s]
        _v, c, _ = compute_verifier_v(pk, msg, sig, p)
        for poly_idx in range(p.l):
            cs1_poly = sparse_poly_mul_int(c, sk["s1"][poly_idx])
            z_poly = sig["z"][poly_idx]
            for j in range(0, p.n, 16):  # 16 coeffs/poly x 4 polys x 400 sigs = 25,600 samples
                zv = z_poly[j]
                cv = cs1_poly[j]
                z_honest_s.append(float(zv))
                cs1_honest_s.append(float(cv))
                y_true_s.append(zv - cv)

    # Rejection distribution-bias audit: disable_z_reject=True vs honest
    N_fault = 450
    fault_all_z: List[float] = []
    fault_all_cs1: List[float] = []
    fault_bnd_z: List[float] = []
    fault_bnd_cs1: List[float] = []
    exceed_sig_count = 0
    bound = p.gamma1 - p.beta

    for idx in range(N_fault):
        msg = f"flt-inv-{idx}".encode()
        sig_f, _ = sign(sk, msg, p, rnd=f"f{idx}".encode().ljust(32, b"\0"), disable_z_reject=True)
        _v, c, _ = compute_verifier_v(pk, msg, sig_f, p)
        hit_sig = False
        for poly_idx in range(p.l):
            cs1_poly = sparse_poly_mul_int(c, sk["s1"][poly_idx])
            z_poly = sig_f["z"][poly_idx]
            for j in range(p.n):
                zv = z_poly[j]
                cv = cs1_poly[j]
                if abs(zv) >= bound:
                    hit_sig = True
                    fault_bnd_z.append(float(zv))
                    fault_bnd_cs1.append(float(cv))
                elif j % 16 == 0:
                    fault_all_z.append(float(zv))
                    fault_all_cs1.append(float(cv))
        if hit_sig:
            exceed_sig_count += 1

    # Invariant 3: SNR scaling when top b in {0, 1, 2, 4, 8} bits of y in [-gamma1+1, gamma1] are leaked
    snr_table = {}
    sig_var = sum(c * c for c in cs1_honest_s) / len(cs1_honest_s)
    width_full = 2 * p.gamma1  # 2^18
    for b in (0, 1, 2, 4, 8, 12):
        if b == 0:
            res_list = z_honest_s
        else:
            step = width_full >> b
            half = step >> 1
            res_list = []
            for yv, zv in zip(y_true_s, z_honest_s):
                # Map y in [-gamma1+1, gamma1] -> u in [0, 2*gamma1 - 1]
                u = p.gamma1 - yv
                u_mid = (u // step) * step + half
                y_est = p.gamma1 - u_mid
                res_list.append(float(zv - y_est))

        mean_r = sum(res_list) / len(res_list)
        noise_var = sum((r - mean_r) ** 2 for r in res_list) / len(res_list)
        emp_snr = sig_var / noise_var
        corr_r = _pearson(res_list, cs1_honest_s)
        # Theoretical samples needed for SE = 0.25 (exact s1 integer recovery)
        n_exact = ((width_full / ((2 ** b) * math.sqrt(12.0))) ** 2) / (p.tau * (0.25 ** 2))
        snr_table[f"b_{b}_bits"] = {
            "bits_leaked": b,
            "empirical_noise_std": round(math.sqrt(noise_var), 2),
            "empirical_snr": float(f"{emp_snr:.4e}"),
            "empirical_corr_zres_cs1": round(corr_r, 5),
            "theoretical_sigs_for_exact_s1": round(n_exact),
        }

    corr_honest_z = round(_pearson(z_honest_s, cs1_honest_s), 5)
    corr_fault_bnd = round(_pearson(fault_bnd_z, fault_bnd_cs1), 5)
    mean_signed_bnd = round(
        sum((1.0 if zv > 0 else -1.0) * cv for zv, cv in zip(fault_bnd_z, fault_bnd_cs1))
        / max(len(fault_bnd_z), 1),
        4,
    )
    hard_viols = [(zv, cv) for zv, cv in zip(fault_bnd_z, fault_bnd_cs1) if abs(zv) > p.gamma1]
    hard_sign_matches = sum(1 for zv, cv in hard_viols if (zv > 0 and cv > 0) or (zv < 0 and cv < 0))
    hard_sign_match_pct = round(100.0 * hard_sign_matches / max(len(hard_viols), 1), 2)

    total_attempts = honest_stats["attempts"]
    total_rejs = total_attempts - N_sigs
    return {
        "invariant3_side_channel_snr": {
            "sample_coords": len(z_honest_s),
            "signal_std_cs1": round(math.sqrt(sig_var), 2),
            "leak_levels": snr_table,
        },
        "invariant4_rejection_sampling": {
            "honest_sigs": N_sigs,
            "total_attempts": total_attempts,
            "mean_attempts_per_sig": round(total_attempts / N_sigs, 3),
            "overall_rejection_rate_pct": round(100.0 * total_rejs / total_attempts, 2),
            "rejection_breakdown": {
                "rej_z": honest_stats["rej_z"],
                "rej_r0": honest_stats["rej_r0"],
                "rej_ct0": honest_stats["rej_ct0"],
                "rej_wt": honest_stats["rej_wt"],
            },
            "honest_corr_z_vs_cs1": corr_honest_z,
            "faulted_disable_z_reject_sigs": N_fault,
            "faulted_sigs_exceeding_bound": exceed_sig_count,
            "faulted_boundary_coords_count": len(fault_bnd_z),
            "faulted_boundary_corr_z_vs_cs1": corr_fault_bnd,
            "faulted_boundary_mean_sgn_z_times_cs1": mean_signed_bnd,
            "hard_gamma1_violations_count": len(hard_viols),
            "hard_violation_sign_match_pct": hard_sign_match_pct,
        },
    }


def audit_canonical_hints_wycheproof() -> dict:
    """Wycheproof-style 5-class negative conformance suite for HintBitUnpack (SUF-CMA)."""
    p = PARAMS["ML-DSA-44"]
    pk, sk = keygen(p, seed=hashlib.sha256(b"wycheproof-hints").digest())

    # Collect 20 valid signatures where poly 0 has >= 2 hints and wt_h < omega
    base_cases = []
    idx = 0
    while len(base_cases) < 20 and idx < 200:
        msg = f"wych-{idx}".encode()
        idx += 1
        sig, _ = sign(sk, msg, p, rnd=idx.to_bytes(32, "little"))
        cnt0 = sig["h_packed"][p.omega]
        if 2 <= cnt0 and sig["wt_h"] < p.omega:
            base_cases.append((msg, sig))

    assert len(base_cases) == 20
    classes = {
        "1_unsorted_indices": {"tested": 0, "strict_rejected": 0, "permissive_accepted": 0},
        "2_duplicate_index": {"tested": 0, "strict_rejected": 0, "permissive_accepted": 0},
        "3_nonzero_trailing_padding": {"tested": 0, "strict_rejected": 0, "permissive_accepted": 0},
        "4_overflow_weight_gt_omega": {"tested": 0, "strict_rejected": 0, "permissive_accepted": 0},
        "5_nonmonotonic_poly_counters": {"tested": 0, "strict_rejected": 0, "permissive_accepted": 0},
    }

    for msg, sig in base_cases:
        orig_hp = bytearray(sig["h_packed"])
        wt = sig["wt_h"]

        # Class 1: swap first two indices in poly 0 (still same decoded hint set!)
        hp1 = bytearray(orig_hp)
        hp1[0], hp1[1] = hp1[1], hp1[0]

        # Class 2: duplicate index 0 onto index 1
        hp2 = bytearray(orig_hp)
        hp2[1] = hp2[0]

        # Class 3: non-zero byte in unused padding slot [wt .. omega - 1]
        hp3 = bytearray(orig_hp)
        hp3[wt] = 1

        # Class 4: overflow counter above omega
        hp4 = bytearray(orig_hp)
        hp4[p.omega + p.k - 1] = p.omega + 1

        # Class 5: non-monotonic cumulative counter (cnt[1] < cnt[0])
        hp5 = bytearray(orig_hp)
        hp5[p.omega + 1] = hp5[p.omega] - 1

        muts = [
            ("1_unsorted_indices", bytes(hp1)),
            ("2_duplicate_index", bytes(hp2)),
            ("3_nonzero_trailing_padding", bytes(hp3)),
            ("4_overflow_weight_gt_omega", bytes(hp4)),
            ("5_nonmonotonic_poly_counters", bytes(hp5)),
        ]
        for cname, hp_bad in muts:
            bad_sig = {"c_tilde": sig["c_tilde"], "z": sig["z"], "h": sig["h"], "h_packed": hp_bad}
            ok_strict, _ = verify(pk, msg, bad_sig, p, strict_hints=True)
            ok_perm, _ = verify(pk, msg, bad_sig, p, strict_hints=False)
            classes[cname]["tested"] += 1
            if not ok_strict:
                classes[cname]["strict_rejected"] += 1
            if ok_perm:
                classes[cname]["permissive_accepted"] += 1

    return {"trials_per_class": 20, "classes": classes}


def run() -> dict:
    t0 = time.perf_counter()
    inv1 = audit_nonce_freshness_and_invertibility()
    inv2 = audit_aabbcc_rank_collapse()
    inv34 = audit_side_channel_snr_and_rejection()
    inv5 = audit_canonical_hints_wycheproof()

    # Assertions
    assert inv1["delta_c_invertible_pct"] >= 99.0
    assert inv1["hedged_unique_masks_30"] == 30
    assert inv1["zero_rng_distinct_msg_unique_masks_30"] == 30

    assert inv2["rank_collapse_by_dimension"]["ML-DSA-TOY-32"]["m_1"]["exact_fq_rank"] == 16
    assert inv2["rank_collapse_by_dimension"]["ML-DSA-TOY-32"]["m_3"]["exact_fq_rank"] == 32
    assert inv2["rank_collapse_by_dimension"]["ML-DSA-44"]["m_1"]["exact_fq_rank"] == 128
    assert inv2["rank_collapse_by_dimension"]["ML-DSA-44"]["m_3"]["exact_fq_rank"] == 256
    assert inv2["defensive_expand_mask_self_test"]["false_positives"] == 0
    assert inv2["defensive_expand_mask_self_test"]["false_negatives"] == 0

    snr_lv = inv34["invariant3_side_channel_snr"]["leak_levels"]
    assert abs(snr_lv["b_0_bits"]["empirical_corr_z_vs_cs1"] if "empirical_corr_z_vs_cs1" in snr_lv["b_0_bits"] else snr_lv["b_0_bits"]["empirical_corr_zres_cs1"]) < 0.02
    assert snr_lv["b_8_bits"]["empirical_snr"] > snr_lv["b_4_bits"]["empirical_snr"] * 100.0

    inv4 = inv34["invariant4_rejection_sampling"]
    assert abs(inv4["honest_corr_z_vs_cs1"]) < 0.02
    assert inv4["faulted_boundary_mean_sgn_z_times_cs1"] > 0.30
    assert inv4["hard_gamma1_violations_count"] >= 5
    assert inv4["hard_violation_sign_match_pct"] == 100.0

    for cname, cdata in inv5["classes"].items():
        assert cdata["strict_rejected"] == cdata["tested"], f"Strict hint failed to reject {cname}"
    assert inv5["classes"]["1_unsorted_indices"]["permissive_accepted"] == 20
    assert inv5["classes"]["3_nonzero_trailing_padding"]["permissive_accepted"] == 20

    return {
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "invariant1_nonce_freshness": inv1,
        "invariant2_aabbcc_rank_collapse": inv2,
        "invariant3_side_channel_snr": inv34["invariant3_side_channel_snr"],
        "invariant4_rejection_sampling": inv34["invariant4_rejection_sampling"],
        "invariant5_canonical_hints_wycheproof": inv5,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
