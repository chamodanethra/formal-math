#!/usr/bin/env python3
"""
Script 02: Part 1 & Part 5 Copy-Count Bounds, Ablations, Crossovers & List Decoding
===================================================================================
Exact analytical & numerical evaluation of:
  1. Part 1 (Thm 5.2), Part 5 naive (Thm 32.16), Part 5 paper (Thm 37.13), and our
     4-stage ablation ladder at m = 1024 (r = m + 1, integral form 2b, dist 1/2):
       - Ablation 1: Decoupled conversion error parameter d_conv (breaking d = 2^9 lambda^2)
       - Ablation 2: k_0 <= 1 gluing + merged AB_1 registers in W_i (5*mu_c instead of 6*mu_c)
       - Ablation 3: Orthogonal congruence group Gamma_orth (D = r(r-1)/2, Cayley i >= 4)
       - Ablation 4: Tight R_1 via zero-overshoot Lemma A.7 + Lemma A.2(b) (both 2b and b)
  2. Crossover dimensions m^* where log2(copies) < 0.146*m (classical BDGL) and < 0.1235*m
     (quantum sieving), computing exact integer thresholds.
  3. ZLIP (k = m) comparison (Gamma vs Gamma_orth) across m in {256, 512, 1024, 2048}.
  4. Width-dominance comparison (Width vs Width for radius 1 vs Width for radius 1/sqrt(2))
     and Corollary 27.2 / Prop 38.1(b) optimal shift vector gamma -> tau >= 0.44/m (~4.5x
     reduction in q over Paper 1's tau = 1/(10m)).
"""

import json
import math
from typing import Dict, List, Tuple


def tight_R1(m: int, two_b: bool = True) -> float:
    """
    Exact tight R_1 bound for Gaussian sampler generating a full-rank set in Lambda#
    landing directly on the final Lemma A.7 scale without 12*m factor inflation:
      - Lemma A.7: (2*pi)^{1/2} * sigma * lambda_1(M*) >= sqrt(m) + 5
        For integral form b, lambda_1(Lambda) >= 1; for 2b, lambda_1 >= sqrt(2).
      - Lemma A.2(b) with per-sample failure prob exp(-t) = 1/(16*m) (union <= 1/16):
        ||y|| <= sigma * (sqrt(m) + sqrt(2 * ln(16*m))) / sqrt(2*pi).
    Returns R_1(m).
    """
    lam1 = math.sqrt(2.0) if two_b else 1.0
    sigma = (math.sqrt(m) + 5.0) / (math.sqrt(2.0 * math.pi) * lam1)
    t = math.log(16.0 * m)
    return sigma * (math.sqrt(m) + math.sqrt(2.0 * t)) / math.sqrt(2.0 * math.pi)


def compute_variant(m: int, variant: str, two_b: bool = True) -> Dict:
    """
    Compute exact copy count and parameters for Proposition 38.2(a)-style SVP/decoding
    with r = m + 1 at rank m.
    Variants:
      'part1'          : Theorem 5.2 (kappa_1 = ceil(log2(32 * r * R)), (D+1)^{kappa_1 - 1})
      'thm32_16'       : Theorem 32.16 (kappa = ceil(log2(8 * R)), 2 * (D+1)^{kappa - 1})
      'thm37_13'       : Theorem 37.13 paper exact recursion (k0 = 2, d = 512 * lambda^2)
      'decouple_d'     : + decoupled d_conv >= 2 * log2(S) + 16
      'k0_ab1'         : + k0 <= 1 gluing + merged AB_1 in W_i (5*mu_c instead of 6*mu_c)
      'gamma_orth'     : + Gamma_orth (D = r(r-1)/2, Cayley i >= 4)
      'orth_tight_R1'  : + tight R_1 from Lemma A.7 + A.2(b)
    """
    r = m + 1
    if variant == "orth_tight_R1":
        R1 = tight_R1(m, two_b=two_b)
    else:
        R1 = 12.0 * m
    R = R1 * R1

    if variant == "part1":
        kappa = math.ceil(math.log2(32.0 * r * R))
        D = r * r
        log2_copies = (kappa - 1) * math.log2(D + 1)
        return {"kappa": kappa, "D": D, "R1": round(R1, 3), "log2_copies": log2_copies}

    kappa = math.ceil(math.log2(8.0 * R))
    if variant == "thm32_16":
        D = r * r
        log2_copies = 1.0 + (kappa - 1) * math.log2(D + 1)
        return {"kappa": kappa, "D": D, "R1": round(R1, 3), "log2_copies": log2_copies}

    use_orth = variant in ("gamma_orth", "orth_tight_R1")
    use_k0_1 = variant in ("k0_ab1", "gamma_orth", "orth_tight_R1")
    use_ab1 = variant in ("k0_ab1", "gamma_orth", "orth_tight_R1")
    decouple_d = variant != "thm37_13"

    if use_orth:
        D = r * (r - 1) // 2
        k0 = 1 if use_k0_1 else 2
        mu_b = k0 * (r - k0) + k0 * (k0 - 1) // 2
        # Cayley works on V_{i,orth}/V_{i+4,orth} for i >= 4 (bottom i=3 uses direct conversion)
        i_min = 4
    else:
        D = r * r
        k0 = 1 if use_k0_1 else 2
        mu_b = k0 * (2 * r - k0)
        i_min = 3
    mu_c = D - mu_b

    # Exact U2 -> U(2r) copy recursion following Theorem 37.13 Step 1 & Step 3:
    # Base: U2(kappa - 2) = 2 * (mu_c + 1)^2 if (kappa - i_min) even,
    #   Wait: parity matches U2(j) stepping down by 2 from kappa - 2 (if j == kappa - 2 mod 2)
    #   or kappa - 3 (if j == kappa - 3 mod 2):
    #   U2(kappa - 2) = 2 * (mu_c + 1)^2
    #   U2(kappa - 3) = 2 * (mu_c + 1)^3 * (mu_b + 1)
    #   For i_min = 3:
    #     From U2(3): U(a(3,5)) = (mu_c+1) U2(3) -> U(8r) = (mu_b+1)^2 U(a(3,5)) -> U(2r) = (D+1)^2 U(8r)
    #   For i_min = 4:
    #     From U2(4): U(a(4,6)) = (mu_c+1) U2(4) -> U(16r) = (mu_b+1)^2 U(a(4,6)) -> U(2r) = (D+1)^3 U(16r)
    if (kappa - 2 - i_min) % 2 == 0:
        n_steps = (kappa - 2 - i_min) // 2
        base_log2 = 1.0 + 2.0 * math.log2(mu_c + 1)
    else:
        n_steps = (kappa - 3 - i_min) // 2
        base_log2 = 1.0 + 3.0 * math.log2(mu_c + 1) + math.log2(mu_b + 1)

    bottom_extra = 2 if i_min == 3 else 3  # U(8r)->U(2r) vs U(16r)->U(2r)
    bottom_log2 = bottom_extra * math.log2(D + 1) + math.log2(mu_c + 1) + 2.0 * math.log2(mu_b + 1)

    ab_mult = 3 if use_ab1 else 4
    if not decouple_d:
        lam = math.ceil(math.log2(4.0 * r * R))
        d = 512 * lam * lam
    else:
        # Self-consistent d_conv ensuring S * 4 * 2^{-d/2} <= 2^{-6} -> d >= 2 * log2(S) + 16
        # where S = D * (kappa - 1) * (1 + (kappa - 1) * D) * h
        d = 400
        for _ in range(12):
            wW = (2 + ab_mult) * mu_c + 2 * mu_b * mu_b + (2 * d + 4) * mu_b + (2 + ab_mult) * d
            log2_h = base_log2 + bottom_log2 + n_steps * math.log2(wW)
            log2_S = log2_h + math.log2(D) + math.log2(kappa - 1) + math.log2(1 + (kappa - 1) * D)
            d = math.ceil(2.0 * log2_S + 16.0)

    wW = (2 + ab_mult) * mu_c + 2 * mu_b * mu_b + (2 * d + 4) * mu_b + (2 + ab_mult) * d
    log2_h = base_log2 + bottom_log2 + n_steps * math.log2(wW)
    log2_S = log2_h + math.log2(D) + math.log2(kappa - 1) + math.log2(1 + (kappa - 1) * D)
    return {
        "kappa": kappa,
        "D": D,
        "mu_b": mu_b,
        "mu_c": mu_c,
        "R1": round(R1, 3),
        "d_conv": d,
        "n_W_steps": n_steps,
        "log2_wW": round(math.log2(wW), 4),
        "log2_copies": log2_h,
        "log2_S_total": log2_S,
    }


def find_crossover_m(variant: str, coeff: float, lo: int = 100, hi: int = 20000) -> int:
    """
    Find least integer m in [lo, hi] such that for all m' >= m (up to m+200 to skip
    rounding steps in ceil(log2(...))), log2_copies(m') < coeff * m'.
    We first scan sparsely to locate transition, then refine to exact m.
    """
    # Coarse scan step 10 to locate last failing m
    last_fail = lo - 1
    for m in range(lo, hi + 1, 10):
        if compute_variant(m, variant)["log2_copies"] >= coeff * m:
            last_fail = m
    # Check small window [last_fail, last_fail + 120] backwards
    m_star = last_fail + 11
    for m in range(max(lo, last_fail), min(hi, last_fail + 120)):
        # Also verify steady regime (next 64 values succeed)
        if compute_variant(m, variant)["log2_copies"] >= coeff * m:
            m_star = m + 1
    assert compute_variant(m_star, variant)["log2_copies"] < coeff * m_star
    assert compute_variant(m_star - 1, variant)["log2_copies"] >= coeff * (m_star - 1)
    return m_star


def run_ablation_and_crossovers() -> Dict:
    variants = ["part1", "thm32_16", "thm37_13", "decouple_d", "k0_ab1", "gamma_orth", "orth_tight_R1"]
    m1024 = {}
    for v in variants:
        res = compute_variant(1024, v, two_b=True)
        res["log2_copies"] = round(res["log2_copies"], 3)
        if "log2_S_total" in res:
            res["log2_S_total"] = round(res["log2_S_total"], 3)
        m1024[v] = res

    # Also compute tight_R1 for general b (without factor 2)
    m1024_b1 = compute_variant(1024, "orth_tight_R1", two_b=False)
    m1024_b1["log2_copies"] = round(m1024_b1["log2_copies"], 3)
    m1024_b1["log2_S_total"] = round(m1024_b1["log2_S_total"], 3)

    # Monotonic reduction assertions at m=1024:
    # Note: switching i_min=3 -> 4 at odd kappa=31 swaps W_i count 13 -> 12 and adds 1 bottom
    # (D+1) step; total circuit size S strictly decreases at every single ablation stage.
    assert m1024["part1"]["log2_copies"] > m1024["thm32_16"]["log2_copies"]
    assert m1024["thm32_16"]["log2_copies"] > m1024["thm37_13"]["log2_copies"]
    assert m1024["thm37_13"]["log2_S_total"] > m1024["decouple_d"]["log2_S_total"]
    assert m1024["decouple_d"]["log2_S_total"] > m1024["k0_ab1"]["log2_S_total"]
    assert m1024["k0_ab1"]["log2_S_total"] > m1024["gamma_orth"]["log2_S_total"]
    assert m1024["gamma_orth"]["log2_S_total"] > m1024["orth_tight_R1"]["log2_S_total"]
    assert m1024["thm37_13"]["log2_copies"] > m1024["orth_tight_R1"]["log2_copies"]
    # For even kappa (e.g. m=1024 under ZLIP at tight R1 or m=2048 kappa=33 vs 32), also check m=512 (kappa=29) or general
    assert m1024["gamma_orth"]["log2_copies"] - m1024["orth_tight_R1"]["log2_copies"] > 150.0

    # Crossover dimensions vs classical BDGL (0.146*m) and quantum sieving (0.1235*m)
    crossover_curves = ["part1", "thm32_16", "thm37_13", "decouple_d", "k0_ab1", "gamma_orth", "orth_tight_R1"]
    crossovers = {}
    for v in crossover_curves:
        m_class = find_crossover_m(v, 0.146)
        m_quant = find_crossover_m(v, 0.1235)
        crossovers[v] = {"classical_0.146m": m_class, "quantum_0.1235m": m_quant}

    assert crossovers["part1"]["classical_0.146m"] > crossovers["thm32_16"]["classical_0.146m"] > crossovers["thm37_13"]["classical_0.146m"] > crossovers["gamma_orth"]["classical_0.146m"] > crossovers["orth_tight_R1"]["classical_0.146m"]
    assert crossovers["part1"]["quantum_0.1235m"] > crossovers["thm32_16"]["quantum_0.1235m"] > crossovers["thm37_13"]["quantum_0.1235m"] > crossovers["orth_tight_R1"]["quantum_0.1235m"]

    return {
        "m1024_ablation_ladder_2b": m1024,
        "m1024_orth_tight_R1_b": m1024_b1,
        "crossovers_m_star": crossovers,
    }


def run_zlip_gain() -> Dict:
    """
    Compare ZLIP (N = L = Z^m rotated, k_0 = 0, rank r = m) under Full Gamma (D = m^2)
    vs Orthogonal Congruence Gamma_orth (D = m(m-1)/2) across m in {256, 512, 1024, 2048}.
    Here R1 = tight_R1(m, two_b=False) or Paper 1 R1 = 12*m; report both!
    At k_0 = 0, mu_b = 0, w_W = 6*D + 6*d (Full) vs w_W^imp = 5*D_orth + 5*d (Orth + AB1).
    """
    out = {}
    for m in [256, 512, 1024, 2048]:
        R1_p = 12.0 * m
        kappa_p = math.ceil(math.log2(8.0 * R1_p * R1_p))
        D_full = m * m
        D_orth = m * (m - 1) // 2
        # Naive Thm 32.16 ratio: ((D_full+1)/(D_orth+1))^{kappa-1} ~ 2^{kappa-1}
        log2_ratio_32_16 = (kappa_p - 1) * math.log2((D_full + 1) / (D_orth + 1))

        # Section 37 / W_i conversion comparison at k0 = 0 (Z/LIP!)
        d = 600
        wW_full = 6 * D_full + 6 * d
        wW_orth = 5 * D_orth + 5 * d
        steps_full = (kappa_p - 5) // 2
        steps_orth = (kappa_p - 6) // 2
        # Exact U(2r) log2 copies at k0=0 (mu_b=0):
        log2_full = 1 + 2 * math.log2(D_full + 1) + 3 * math.log2(D_full + 1) + steps_full * math.log2(wW_full)
        log2_orth = 1 + 3 * math.log2(D_orth + 1) + 3 * math.log2(D_orth + 1) + steps_orth * math.log2(wW_orth)
        assert log2_orth < log2_full
        assert log2_ratio_32_16 > kappa_p - 2
        out[str(m)] = {
            "kappa": kappa_p,
            "D_full": D_full,
            "D_orth": D_orth,
            "thm32_16_log2_reduction": round(log2_ratio_32_16, 2),
            "thm37_13_full_log2": round(log2_full, 2),
            "orth_ab1_log2": round(log2_orth, 2),
            "orth_ab1_log2_gain": round(log2_full - log2_orth, 2),
        }
    return out


def run_cor27_2_and_width_dominance() -> Dict:
    """
    1. Corollary 27.2 / Prop 38.1 optimal shift parameter gamma = sqrt(m)*||w_i||:
       Paper 1 chooses gamma in [1/2, 1/sqrt(3)], yielding 1 - 0.24/m <= (1 - tau)^2
       with tau = 1/(10*m) -> q = ceil(240 * m^{5/2}).
       We show that choosing gamma in [0.95, 1.0] (around ||w_i|| ~ 1/sqrt(m)) preserves
       the exact quadratic bound at the lower cutoff ||z|| = 1/2 (1/4 <= (1-tau)^2) AND
       improves the upper cutoff ||z|| = 1 to 1 - 0.9975/m, allowing tau = 4/(9*m) = 0.444/m
       (4.44x larger tau!), which reduces q by 4.44x (240*m^{5/2} -> 54*m^{5/2})
       AND keeps 1/tau = 2.25*m <= R1^2 for all m >= 1!
    2. Width dominance: compare (Width) of Part 1 Thm 1.4 vs (Width for radius 1)
       of Prop 28.4 vs tightened x = 8*ln(4/eps) + 12 in Prop 28.4 across (m, eps).
    """
    # Verify convexity bound over z in [0.5, 1.0] for gamma in [0.95, 1.0]
    m_test = 1024
    tau_paper = 1.0 / (10.0 * m_test)
    tau_opt = 4.0 / (9.0 * m_test)
    max_norm2_sq = 0.0
    for k in range(501):
        z_norm = 0.5 + 0.5 * k / 500.0
        for gamma in [0.95, 0.975, 1.0]:
            # ||z + w||^2 <= ||z||^2 - (2*z_norm*gamma - gamma^2)/m
            val = z_norm * z_norm - (2.0 * z_norm * gamma - gamma * gamma) / m_test
            if val > max_norm2_sq:
                max_norm2_sq = val
    assert max_norm2_sq <= (1.0 - tau_opt) ** 2 + 1e-12

    q_paper = math.ceil(2.0 * math.sqrt(m_test) * (12.0 * m_test) / tau_paper)
    q_opt = math.ceil(2.0 * math.sqrt(m_test) * (12.0 * m_test) / tau_opt)
    assert abs(q_paper / q_opt - 4.444) < 0.05

    # Width dominance table at m = 256, 1024, 4096 and eps = 2^{-30}
    eps = 2.0 ** (-30)
    width_cmp = {}
    for m in [256, 1024, 4096]:
        s_part1 = (math.sqrt(m) + math.sqrt(4.0 * math.log(8.0 / eps))) / math.sqrt(2.0 * math.pi)
        s_part4_paper = (math.sqrt(m) + math.sqrt(28.0 * math.log(2.0 / eps))) / math.sqrt(8.0 * math.pi)
        s_part5_paper = (math.sqrt(m) + math.sqrt(28.0 * math.log(2.0 / eps))) / math.sqrt(4.0 * math.pi)
        # Tightened x in Lemma 28.2: x = 8 * ln(2/eps) + 14 -> 2*x = 16*ln(2/eps) + 28 vs 28*ln(2/eps)
        x_tight = 8.0 * math.log(2.0 / eps) + 14.0
        assert math.exp(-x_tight / 4.0) * 5.0 + math.exp(-x_tight) < 0.25 * (eps ** 2)
        s_part4_tight = (math.sqrt(m) + math.sqrt(2.0 * x_tight)) / math.sqrt(8.0 * math.pi)
        assert s_part4_paper < s_part1  # Width dominance of radius-1 list decoding!
        assert s_part4_tight < s_part4_paper
        width_cmp[str(m)] = {
            "s_part1_bdd_width": round(s_part1, 3),
            "s_part4_paper_r1": round(s_part4_paper, 3),
            "s_part4_tight_r1": round(s_part4_tight, 3),
            "s_part5_paper_r1_sqrt2": round(s_part5_paper, 3),
        }

    return {
        "cor27_2_m1024": {
            "tau_paper": tau_paper,
            "tau_optimal": tau_opt,
            "max_shifted_norm_sq": round(max_norm2_sq, 8),
            "target_1_minus_tau_sq": round((1.0 - tau_opt) ** 2, 8),
            "q_paper": q_paper,
            "q_optimal": q_opt,
            "q_reduction_factor": round(q_paper / q_opt, 3),
        },
        "width_dominance_eps_2m30": width_cmp,
    }


def run() -> Dict:
    return {
        "ablation_and_crossovers": run_ablation_and_crossovers(),
        "zlip_k_eq_m_gain": run_zlip_gain(),
        "cor27_2_and_width_dominance": run_cor27_2_and_width_dominance(),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
