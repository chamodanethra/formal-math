# ML-DSA (FIPS 204) Cryptanalysis & PQC Migration Risk Assessment

Pure-Python (standard-library only) cryptanalytic audit of NIST FIPS 204 (**ML-DSA-44**, **ML-DSA-65**, **ML-DSA-87**) spanning classical & quantum lattice security margins, galactic quasi-polynomial quantum algorithms + worst-case SIVP reductions, black-box honest-signature `$t_0$` recovery & statistical bias auditing, algebraic cyclotomic ring structure, and implementation invariant collapse & defensive conformance verification.

> **Terminology Note:** **ML-DSA (FIPS 204)** is a *digital signature scheme* (authentication & integrity), while **ML-KEM (FIPS 203)** is NIST's key-encapsulation/encryption scheme. Both share the $R_q = \mathbb{Z}_{8380417}[X]/(X^{256}+1)$ Module-LWE substrate analyzed here.

## Structure

- [`mldsa_core.py`](mldsa_core.py): Self-contained pure-Python FIPS 204 reference engine (exact NTT/INTT mod $8380417$, `Power2Round`, `Decompose`, `MakeHint`, `UseHint`, canonical vs permissive `HintBitUnpack`, hedged SHAKE-256 `Sign`, strict `Verify`, and exact black-box unwrapped observable $Y_{i,j}$).
- [`scripts/01_lattice_security_estimator.py`](scripts/01_lattice_security_estimator.py): Primal uSVP/BDD, Dual / MATZOV / Ducas–Pulles corrected dual-sieve, Hybrid Kannan & GVW17 Babai-MITM, MSIS ($\ell_2$-box lower bound, spec $\ell_\infty$, SUF-CMA), SelfTargetMSIS QROM gap, NIST `MAXDEPTH` quantum gate-depth penalties, and Paper 1 + black-box $t_0$-recovery synergy.
- [`scripts/02_honest_signature_t0_and_bias_audit.py`](scripts/02_honest_signature_t0_and_bias_audit.py): Zero-fault black-box $t_0$ recovery (100% exact integer convergence via Hard-Box Polytope MLE on scaled `ML-DSA-TOY-32` and live Conjugate-Gradient OLS on full $n=256$ `ML-DSA-44`) plus statistical bias audit across `z`, `q-1` `Decompose` edge case, and hint bits.
- [`scripts/03_algebraic_and_subfield_attacks.py`](scripts/03_algebraic_and_subfield_attacks.py): Cyclotomic subfield norm/trace descent over $\mathbb{Q}(\zeta_{512}) \supset \mathbb{Q}(\zeta_{512/r})$, NTT zero-slot empirical uniformity, 256-automorphism Galois isometry verification, and Paper 3 (Anthropic Nov 2026) Theorem 20.1 / Remark 18.7 / Corollary 18.10 SIVP bounds.
- [`scripts/04_implementation_invariants_and_fragility.py`](scripts/04_implementation_invariants_and_fragility.py): Quantitative invariant-collapse proofs (nonce collision invertibility, Bernstein-2026 "AABBCC" $\mathbb{F}_q$-rank collapse & health check, $4^b$ side-channel SNR scaling, rejection-check bypass boundary bias, and 5-class Wycheproof-style canonical hint conformance suite).
- [`scripts/05_migration_risk_and_hybrid_analysis.py`](scripts/05_migration_risk_and_hybrid_analysis.py): Quantitative comparison matrix across ML-DSA-44/65/87, Hybrid Ed25519 + ML-DSA-65, and SLH-DSA (FIPS 205), plus a 10-point migration & hardening checklist.
- [`run_all_cryptanalysis.py`](run_all_cryptanalysis.py): Unified verification runner writing structured results to [`results/summary.json`](results/summary.json).
- [`REPORT.md`](REPORT.md): Full technical report cross-checked against `results/summary.json`.

## Reproduce

```bash
python3 mldsa_cryptanalysis/run_all_cryptanalysis.py
```

Requires only Python 3 standard library (`math`, `hashlib`, `random`, `json`, `os`, `sys`, `time`).
