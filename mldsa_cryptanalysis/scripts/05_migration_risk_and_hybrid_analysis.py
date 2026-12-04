"""
Script 05: Quantitative PQC Migration Risk Matrix & Hardening Recommendations.

Synthesizes verified outputs from Scripts 01-04 into a decision-ready comparison across:
- ML-DSA-44 (FIPS 204 Cat 2)
- ML-DSA-65 (FIPS 204 Cat 3)
- ML-DSA-87 (FIPS 204 Cat 5)
- Hybrid Ed25519 + ML-DSA-65 (Composite PQ + Classical Defense-in-Depth)
- SLH-DSA-SHA2-128s / 192s (FIPS 205 Hash-Based Stateless Signatures)
"""

from __future__ import annotations

import os
import sys
from typing import Dict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mldsa_core import PARAMS


def run(s1: dict, s2: dict, s3: dict, s4: dict) -> dict:
    comparison_table = {}

    for pname in ("ML-DSA-44", "ML-DSA-65", "ML-DSA-87"):
        p = PARAMS[pname]
        d1 = s1["schemes"][pname]
        d2 = s2["mldsa44_live_t0_and_bias_audit"]["full_t0_recovery_scaling"][pname]
        d3 = s3["paper3_sivp_equivalence"][pname]

        mlwe_c = d1["mlwe_primal_full_t"]["costs"]["c_core_svp_bdgl16"]
        mlwe_c_gates = d1["mlwe_primal_full_t"]["costs"]["c_gates_agps20"]
        mlwe_q = d1["mlwe_primal_full_t"]["costs"]["q_core_svp_laarhoven16"]
        mlwe_q_md64 = d1["mlwe_primal_full_t"]["costs"]["q_gates_maxdepth64"]
        msis_l2_c = d1["msis_forgery"]["l2_box_lower_bound_euf"]["costs"]["c_core_svp_bdgl16"]
        msis_linf_c = d1["msis_forgery"]["linf_spec_calibrated_euf"]["costs"]["c_core_svp_bdgl16"]

        comparison_table[pname] = {
            "standard": "FIPS 204",
            "security_category": d1["nist_category"],
            "pk_bytes": p.pk_bytes,
            "sig_bytes": p.sig_bytes,
            "pk_plus_sig_bytes": p.pk_bytes + p.sig_bytes,
            "classical_assumption": "None (lattice only)",
            "pq_assumption": "MLWE + MSIS + SelfTargetMSIS over Z_q[X]/(X^256+1)",
            "mlwe_c_core_svp_bits": mlwe_c,
            "mlwe_c_agps20_gates": mlwe_c_gates,
            "mlwe_q_core_svp_bits": mlwe_q,
            "mlwe_q_maxdepth64_gates": mlwe_q_md64,
            "msis_l2_lower_bound_c_svp": msis_l2_c,
            "msis_linf_spec_c_svp": msis_linf_c,
            "paper1_post_t0_log2_steps": d1["paper1_plus_t0_synergy"]["post_blackbox_t0_recovery"]["our_tightened_log2_steps"],
            "honest_t0_exact_ols_log2_sigs": d2["log2_sigs_full_13bit_ols"],
            "paper3_sivp_dual_rhf": d3["theorem20_1_dual_rhf_2_pow_vartheta"],
            "headroom_c_gates_vs_target": round(mlwe_c_gates - p.lam, 2),
            "headroom_c_core_svp_vs_target": round(mlwe_c - p.lam, 2),
        }

    # Hybrid Ed25519 + ML-DSA-65
    d65 = comparison_table["ML-DSA-65"]
    comparison_table["Hybrid_Ed25519_plus_ML-DSA-65"] = {
        "standard": "Composite (RFC 8032 + FIPS 204)",
        "security_category": 3,
        "pk_bytes": 32 + d65["pk_bytes"],     # 1,984 B
        "sig_bytes": 64 + d65["sig_bytes"],   # 3,373 B (+ domain separation header)
        "pk_plus_sig_bytes": 32 + 64 + d65["pk_plus_sig_bytes"],
        "classical_assumption": "Curve25519 ECDLP (~128 bits classical)",
        "pq_assumption": d65["pq_assumption"],
        "classical_attack_requires_both": True,
        "quantum_security_bits": d65["mlwe_q_maxdepth64_gates"],
        "recommendation": "RECOMMENDED default for TLS, API auth, and general enterprise PQC migration.",
    }

    # Hash-based fallback: SLH-DSA (FIPS 205)
    comparison_table["SLH-DSA-SHA2-128s"] = {
        "standard": "FIPS 205 (Hash-Based)",
        "security_category": 1,
        "pk_bytes": 32,
        "sig_bytes": 7856,
        "pk_plus_sig_bytes": 7888,
        "classical_assumption": "None",
        "pq_assumption": "SHA-256 second-preimage / PRF security only (zero lattice structure)",
        "classical_bits": 128,
        "quantum_bits_grover_preimage": 64,  # multi-target/hash collision-free randomized tree security ~128-bit Cat 1
        "recommendation": "RECOMMENDED offline trust anchors / Root CA certificates / firmware fallback.",
    }
    comparison_table["SLH-DSA-SHA2-192s"] = {
        "standard": "FIPS 205 (Hash-Based)",
        "security_category": 3,
        "pk_bytes": 48,
        "sig_bytes": 16224,
        "pk_plus_sig_bytes": 16272,
        "classical_assumption": "None",
        "pq_assumption": "SHA-256 / SHA-512 hash security only",
        "classical_bits": 192,
        "recommendation": "RECOMMENDED high-assurance long-lived root certificates (>= 20-year lifetime).",
    }

    # Fragility summary directly extracted from Script 04
    inv1 = s4["invariant1_nonce_freshness"]
    inv2 = s4["invariant2_aabbcc_rank_collapse"]
    inv3 = s4["invariant3_side_channel_snr"]["leak_levels"]
    inv4 = s4["invariant4_rejection_sampling"]
    inv5 = s4["invariant5_canonical_hints_wycheproof"]

    implementation_risk_summary = {
        "nonce_reuse_invertibility_pct": inv1["delta_c_invertible_pct"],
        "aabbcc_full_rank_m256_sigs_needed": 3,
        "aabbcc_full_rank_verified_m3": inv2["rank_collapse_by_dimension"]["ML-DSA-44"]["m_3"]["exact_fq_rank"],
        "msb_leak_4bit_exact_s1_sigs": inv3["b_4_bits"]["theoretical_sigs_for_exact_s1"],
        "msb_leak_8bit_exact_s1_sigs": inv3["b_8_bits"]["theoretical_sigs_for_exact_s1"],
        "rejection_bypass_boundary_corr": inv4["faulted_boundary_corr_z_vs_cs1"],
        "wycheproof_noncanonical_hint_classes_rejected_strict": sum(
            1 for c in inv5["classes"].values() if c["strict_rejected"] == c["tested"]
        ),
        "wycheproof_classes_accepted_permissive": sum(
            1 for c in inv5["classes"].values() if c["permissive_accepted"] > 0
        ),
    }

    asset_recommendations = {
        "tls_api_interactive_auth": {
            "choice": "Hybrid Ed25519 + ML-DSA-65 (or ML-DSA-65 when pure PQ required)",
            "rationale": "Avoids ML-DSA-44's thin 112.5-bit Q-SVP / 124.0-bit C-SVP margin and protects against classical regression or single-implementation nonce bugs.",
        },
        "code_and_firmware_signing": {
            "choice": "ML-DSA-87 (or dual ML-DSA-87 + SLH-DSA-SHA2-192s)",
            "rationale": "Verification latency dominates; bandwidth is negligible vs binaries; ML-DSA-87 delivers 252.4-bit C-SVP / 229.0-bit Q-SVP headroom.",
        },
        "root_ca_and_long_term_trust_anchors": {
            "choice": "SLH-DSA-SHA2-192s or dual-signed Root (ML-DSA-87 + SLH-DSA)",
            "rationale": "Removes all structured lattice & SelfTargetMSIS assumptions on 15-30 year root keys where signing happens rarely offline.",
        },
        "ml_dsa_44_status": {
            "choice": "DISCOURAGED for new long-lived infrastructure unless strictly bandwidth-constrained",
            "rationale": "LWE C-SVP is 124.0 bits (slightly under 128 before gate factor +16.4), l2-box MSIS lower bound is 113.2 bits, Q-SVP is 112.5 bits, and t0 OLS drops fastest among the 3 sets.",
        },
    }

    hardening_checklist = [
        "1. Clarify scope: migrate BOTH confidentiality (ML-KEM / FIPS 203 for key encapsulation/encryption) AND authentication (ML-DSA / FIPS 204 for signatures).",
        "2. Standardize on ML-DSA-65 or ML-DSA-87 (avoid solo ML-DSA-44 for 10+ year infrastructure).",
        "3. Prefer Composite Hybrid signatures (Ed25519 + ML-DSA-65 with strict domain separation) during 2026-2030 transition.",
        "4. Mandate FIPS 204 hedged signing (rho'' = H(K || rnd || mu)) with hardware/CSPRNG rnd, never pure unhedged RNG or bare deterministic-without-K.",
        "5. Enforce power-on & runtime ExpandMask health checks (lag-1 pair repetition rate & variance) to prevent Bernstein-2026 'AABBCC' rank collapse.",
        "6. Run NIST ACVP + Wycheproof-style negative HintBitUnpack conformance tests (reject unsorted indices, duplicates, non-zero trailing padding, counter non-monotonicity).",
        "7. Implement constant-time NTT, masked arithmetic, and zero secret-dependent branching in Decompose/LowBits/rejection checks.",
        "8. Deploy redundant fault-injection re-checks on ||z||_inf < gamma1 - beta and ||r0||_inf < gamma2 - beta before signature emission.",
        "9. Rotate high-volume signing keys well before 2^30 signatures under a single key if stealth full-t0 statistical recovery must be bounded, while recognizing FIPS 204 already budgets public t0.",
        "10. Maintain crypto-agility with SLH-DSA (FIPS 205) for offline root CAs and immutable boot firmware.",
    ]

    assert comparison_table["ML-DSA-44"]["mlwe_c_core_svp_bits"] < 128.0
    assert comparison_table["ML-DSA-65"]["mlwe_c_agps20_gates"] > 192.0
    assert comparison_table["ML-DSA-87"]["mlwe_c_agps20_gates"] > 256.0
    assert implementation_risk_summary["wycheproof_noncanonical_hint_classes_rejected_strict"] == 5

    return {
        "scheme_comparison_matrix": comparison_table,
        "implementation_risk_summary": implementation_risk_summary,
        "asset_recommendations": asset_recommendations,
        "hardening_checklist": hardening_checklist,
    }
