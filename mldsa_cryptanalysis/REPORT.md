# Comprehensive Cryptanalysis of ML-DSA (FIPS 204) for Post-Quantum Migration

**Migration Verdict:** **Proceed with PQC migration—ML-DSA's mathematical core is unbroken classically and quantumly.** Neither BKZ/sieving, algebraic subfield/Galois structure, black-box `$t_0$` leakage, nor galactic quasi-polynomial quantum algorithms break FIPS 204's security assumptions. However, **do not migrate blindly to solo `ML-DSA-44`**. The decisive operational risk is **implementation fragility** combined with **`ML-DSA-44`'s thin security margin**. Recommended default: **Composite Hybrid `Ed25519 + ML-DSA-65`** (or `ML-DSA-87` for code signing and **SLH-DSA / FIPS 205** for long-lived offline Root CAs) enforced with strict constant-time, hedged-nonce, and canonical-hint conformance checks.

> **Terminology Note:** **ML-DSA (FIPS 204)** is NIST's post-quantum *digital signature* standard (authentication & integrity), whereas **ML-KEM (FIPS 203)** is NIST's post-quantum *key-encapsulation / encryption* standard (confidentiality). Both share the Module-LWE hardness foundation over $R_q = \mathbb{Z}_{8380417}[X]/(X^{256}+1)$ analyzed here.

```mermaid
flowchart TD
    A["PQC Authentication Migration"] --> B{"Mathematical Core (MLWE + MSIS)"}
    B --> C["Classical / Quantum Sieving"]
    B --> D["Galactic Quantum + Paper 3 SIVP"]
    B --> E["Black-Box t0 + Algebraic Subfield"]
    C --> F["ML-DSA-44 thin (112.5b Q-SVP) | 65/87 robust"]
    D --> F
    E --> F
    A --> G{"Implementation Invariants (Real Threat)"}
    G --> H["Nonce reuse / AABBCC pair bug -> 2-3 sig break"]
    G --> I["MSB mask side-channel -> 4^b SNR blowup"]
    G --> J["Rejection fault / Non-canonical hints -> Forgery/Leak"]
    F --> K["Migrate to Hybrid Ed25519 + ML-DSA-65 / SLH-DSA"]
    H --> K
    I --> K
    J --> K
```

All telemetry below is directly verified in Python 3 stdlib by [`run_all_cryptanalysis.py`](file:///Users/nethra/Documents/Leisure/Mathematics/formal-math/mldsa_cryptanalysis/run_all_cryptanalysis.py) (`ALL_PASSED` in `64.505s`, [`results/summary.json`](file:///Users/nethra/Documents/Leisure/Mathematics/formal-math/mldsa_cryptanalysis/results/summary.json)).

---

## 1. Classical & Quantum Lattice Margins (`01_lattice_security_estimator.py`)

We evaluated Primal uSVP/BDD, Albrecht Dual + MATZOV vs. Ducas–Pulles corrected dual-sieve, Hybrid Kannan & GVW17 Babai-MITM, and Module-SIS forgery bounds ($\ell_2$-box lower bound, $\ell_\infty$ calibrated EUF-CMA, and SUF-CMA) across classical and quantum cost models:

| Scheme | Cat / Target | MLWE $\beta$ | C-Core-SVP (`0.2925*b`) | C-Gates (AGPS20) | Q-Core-SVP (`0.2653*b`) | Q-`MAXDEPTH64` | MSIS $\ell_2$ LB C-SVP | MSIS $\ell_\infty$ EUF C-SVP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ML-DSA-44** | Cat 2 (`128b`) | `424` | `124.01` | `140.41` | `112.49` | `125.07` | `113.19` | `124.89` |
| **ML-DSA-65** | Cat 3 (`192b`) | `624` | `182.51` | `198.91` | `165.55` | `176.33` | `168.47` | `184.55` |
| **ML-DSA-87** | Cat 5 (`256b`) | `863` | `252.41` | `268.81` | `228.95` | `237.59` | `242.17` | `263.23` |

Key findings from [`scripts/01_lattice_security_estimator.py`](file:///Users/nethra/Documents/Leisure/Mathematics/formal-math/mldsa_cryptanalysis/scripts/01_lattice_security_estimator.py):
- **ML-DSA-44 is the tightest profile:** Full-$t$ MLWE sits at `124.01` Classical Core-SVP (`140.41` AGPS20 gates) and `112.49` Quantum Core-SVP (`125.07` under `MAXDEPTH64`), while the $\ell_2$-box MSIS lower bound sits at `113.19` Classical Core-SVP (`102.67` Q-SVP).
- **Dual / MATZOV vs. Ducas–Pulles:** Accounting for sample non-independence restores `+9.3` bits over optimistic MATZOV (`133.91 -> 143.21` gates for 44, `192.41 -> 201.71` for 65, `262.31 -> 271.61` for 87), leaving Primal uSVP as the tighter key-recovery estimate.
- **Hybrid Primal + Guessing/MITM:** Fails to improve on Primal uSVP: per-guess Kannan hits optimal `k_guess = 0`, and single-BKZ GVW17 Babai-MITM costs `158.51`, `236.94`, and `336.08` gates across ML-DSA-44/65/87.
- **Paper 1 + Black-Box $t_0$ Recovery Synergy:** Removing $t_0$ truncation noise drops the Paper 1 error ratio $\omega$ from `1672.19`/`915.89` to `1.0` and list-decoding rank $k^*$ from `45 -> 9`, `111 -> 12`, and `77 -> 16`. Even combined with our `6,636.32x` Part 3 $C_M$ tightening from `paper01_analysis_and_improvements`, total step count remains **$2^{1{,}011{,}664.8}$** (ML-DSA-44), **$2^{1{,}854{,}718.8}$** (ML-DSA-65), and **$2^{3{,}372{,}216.0}$** (ML-DSA-87)—completely galactic.

---

## 2. Black-Box $t_0$ Recovery & Statistical Bias Audit (`02_honest_signature_t0_and_bias_audit.py`)

Using only public `(pk, msg, sig)` from 100% honest FIPS 204 signatures (zero faults, zero side-channels), [`mldsa_core.py`](file:///Users/nethra/Documents/Leisure/Mathematics/formal-math/mldsa_cryptanalysis/mldsa_core.py) defines the unwrapped observable:
$$Y_{i,j} = \mathrm{mod}^\pm\big(v_{i,j} - \mathrm{UseHint}(h_{i,j}, v_{i,j}) \cdot 2\gamma_2,\; q\big) = (c_i t_0)_j + r_{0,i,j} \quad \text{exact over } \mathbb{Z}.$$

Empirical verification in [`scripts/02_honest_signature_t0_and_bias_audit.py`](file:///Users/nethra/Documents/Leisure/Mathematics/formal-math/mldsa_cryptanalysis/scripts/02_honest_signature_t0_and_bias_audit.py):
- **0 mismatches across 890,240 total coordinates** (`71,040` core self-test + `204,800` Toy-32 + `614,400` live `ML-DSA-44`).
- **Scaled `ML-DSA-TOY-32` ($n=32, d=7, \gamma_2=1024$):** At $N = 2{,}000$, Conjugate-Gradient OLS gives RMSE `4.3737` (`5/64 = 7.81%` exact integers), whereas **Iterative Hard-Box Polytope MLE achieves RMSE `0.1861` and `64/64 = 100.0%` exact integer recovery** of $t_0$. At $N=3{,}200$, Polytope MLE reaches RMSE `0.0272` (`145.6x` lower error than OLS) and Pearson $r = 1.0$.
- **Live Full-$n=256$ `ML-DSA-44` (`N=600` honest signatures):** Empirical OLS RMSE = `339.46` (vs. theoretical `359.1356`, ratio `0.9452`), **Pearson $r = 0.99003$**, recovering `2.80` bits per coefficient of $t_0$. Full 13-bit OLS recovery extrapolates to `1.24e9` (`2^30.21`), `7.45e9` (`2^32.80`), and `6.09e9` (`2^32.50`) signatures for ML-DSA-44/65/87 (faster with polytope constraints). **Security implication:** FIPS 204 already budgets key-recovery security assuming $t_0$ is public (full-$t$ MLWE vs. $t_1$-only gap of `142.44`–`250.07` bits), so this does not reduce FIPS 204 security below spec.
- **Zero Secret $(s_1, s_2)$ Leakage:** Across `76,800` honest coordinates, `Corr(z, c*s1) = 0.00416`. Across `51,200` coordinates, hint indicator bits correlate with `|c*t0|` (`r = 0.1966`) and show zero correlation with `|c*s1|` (`0.0098`) or `|c*s2|` (`0.0005`). The `q - 1` `Decompose` asymmetry has probability `1/q = 1.193e-7` (`23.0` bits), needing $\sim 7.02 \times 10^{13}$ signatures to detect.

---

## 3. Algebraic Ring, Subfield, Galois & Paper 3 SIVP (`03_algebraic_and_subfield_attacks.py`)

Verified results from [`scripts/03_algebraic_and_subfield_attacks.py`](file:///Users/nethra/Documents/Leisure/Mathematics/formal-math/mldsa_cryptanalysis/scripts/03_algebraic_and_subfield_attacks.py):
- **Cyclotomic Subfield Descent Fails:** Empirical relative norm down $\mathbb{Q}(\zeta_{512}) \supset \mathbb{Q}(\zeta_{512/r})$ reaches mean $\ell_\infty$ = `16.85B` ($\eta=2$, $2{,}011\times q$) and `1.16T` ($\eta=4$) at $r=8$. For $r \in \{2, 4\}$, $t = As_1 + s_2$ is non-multiplicative under relative norm and linear trace descent produces uniform cross-coset noise mod $q$.
- **NTT Zero-Divisors Reveal Zero Secret Info:** Across `3,840,000` NTT slots (`15,000` challenges), `1` zero occurred (theoretical Poisson expectation `0.4582`, nibble $\chi^2_{15} = 23.3$). Even when $\hat{c}_j = 0$, $\hat{z}_j = \hat{y}_j$ masks $s_1$ completely.
- **Galois Automorphism Ceiling ($\le 8$ bits):** All `256` automorphisms $\sigma_k(X)=X^k$ were verified as exact $\ell_2/\ell_\infty$ isometries and ring homomorphisms; ideal/module-lattice exploitation saves at most `4`–`8` bits sub-asymptotically.
- **Paper 3 (Anthropic Nov 2026) Worst-Case SIVP Bounds:** Evaluating Theorem 20.1 yields $N_* \in \{2224.6, 2899.7, 3893.1\}$, $\vartheta \in \{0.004759, 0.003501, 0.002719\}$, and dual root Hermite factors $2^\vartheta \in \{1.003304, 1.002430, 1.001887\}$—matching MLWE $\delta_0(\beta)$ behavior, but four theorem hypotheses fail concretely on ML-DSA (Module-LWE vs. unstructured LWE, sample deficit $m < N_*$, Remark 18.7 requiring $\alpha q \gtrsim 10^{11}$ vs. ML-DSA's `3.545`–`6.472`, and high-degree polynomial overheads).

---

## 4. Implementation Fragility & Invariant Collapse (`04_implementation_invariants_and_fragility.py`)

Five mathematical invariants were stress-tested on our `ML-DSA-44` reference engine in [`scripts/04_implementation_invariants_and_fragility.py`](file:///Users/nethra/Documents/Leisure/Mathematics/formal-math/mldsa_cryptanalysis/scripts/04_implementation_invariants_and_fragility.py):

| Security Invariant | Failure Mode | Verified Quantitative Collapse | Mandatory Countermeasure |
| :--- | :--- | :--- | :--- |
| **1. Nonce Freshness** | Ephemeral $y$ reuse across 2 messages | **`500/500 = 100.0%`** $\Delta c$ invertible in $R_q$ (exact algebraic solve) | Hedged `rho'' = SHAKE256(K || rnd || mu)` (`30/30` unique even at `rnd=0` for diff msgs) |
| **2. Mask Independence** | Bernstein (2026) "AABBCC" $y_{2j}=y_{2j+1}$ bug | Exact $\mathbb{F}_q$ rank = **`128, 256, 256`** at $m=1,2,3$ sigs (breaks in 2–3 sigs!) | `ExpandMask` lag-1/pair health test (`0` FP, `0` FN across 100 masks) |
| **3. Constant-Time Masking** | Leaking $b$ MSBs of $y$ | SNR grows by **$4^b$**: `b=8 -> 35,849` sigs; `b=12 -> 140` sigs (`r=+0.423`) | Constant-time `ExpandMask`/NTT + Boolean-to-arithmetic masking |
| **4. Rejection Sampling** | Faulting/omitting `\|\|z\|\|_inf < gamma1 - beta` | `269` boundary coords (`mean sgn(z)*cs1 = +0.8141`), `11` hard `\|z\|>gamma1` violations with **`100.0%` sign match** | Redundant double-check of all 4 bounds prior to signature serialization |
| **5. Canonical Hints** | Skipping `HintBitUnpack` checks | Permissive decoder accepts **`20/20`** unsorted & **`20/20`** nonzero-padded hints | Strict FIPS 204 Algorithm 21 decoding (**`5/5` classes `100%` rejected**) + Wycheproof CI tests |

---

## 5. PQC Migration Decision Matrix (`05_migration_risk_and_hybrid_analysis.py`)

| Option | PK / Sig Bytes | Classical Margin | PQ Margin (`Q-MAXDEPTH64`) | Lattice Assumption Exposure | Best Deployment Role |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **ML-DSA-44** | `1,312 / 2,420` | `None` | `125.07b` (`112.49b` Q-SVP) | Single scheme, tightest margin | Avoid for new long-lived roots |
| **ML-DSA-65** | `1,952 / 3,309` | `None` | `176.33b` (`165.55b` Q-SVP) | Single scheme | Pure-PQ enterprise TLS / auth |
| **Hybrid Ed25519 + ML-DSA-65** | `1,984 / 3,373` | `~128b` ECDLP | `176.33b` | Must break **both** | **Recommended default (TLS, API, certs)** |
| **ML-DSA-87** | `2,592 / 4,627` | `None` | `237.59b` (`228.95b` Q-SVP) | Single scheme | Code & firmware signing |
| **SLH-DSA-SHA2-192s** | `48 / 16,224` | `192b` Hash | Cat 3 Hash (`0` lattice) | **Zero lattice assumptions** | Offline Root CAs / recovery anchors |

**Bottom Line:** Migrate confidently using **Hybrid Ed25519 + ML-DSA-65** (plus **ML-DSA-87 / SLH-DSA** for high-value signing and trust anchors), and treat constant-time implementation, hedged nonces, `ExpandMask` health checks, and strict Wycheproof hint verification as mandatory engineering gates.
