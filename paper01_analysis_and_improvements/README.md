# Critical Analysis & Improvements for Paper 1 (Galactic Lattice Algorithms)

Executable pure-Python (stdlib-only) verification suite and technical analysis accompanying Paper 1 ([01-quasi-polynomial-quantum-algorithms.pdf](file:///Users/nethra/Documents/Leisure/Mathematics/formal-math/lattices/papers/01-quasi-polynomial-quantum-algorithms.pdf)) and its Lean 4 formalization ([Constants.lean](file:///Users/nethra/Documents/Leisure/Mathematics/formal-math/lattices/proof/QL/P01/Constants.lean)).

## Quick Start

```bash
python3 paper01_analysis_and_improvements/run_all_verifications.py
```

All 5 scripts run sequentially in ~1.2 seconds, execute assertions covering every claim, and write consolidated verified results to [`results/summary.json`](file:///Users/nethra/Documents/Leisure/Mathematics/formal-math/paper01_analysis_and_improvements/results/summary.json).

## Directory Structure

- [`run_all_verifications.py`](file:///Users/nethra/Documents/Leisure/Mathematics/formal-math/paper01_analysis_and_improvements/run_all_verifications.py) — Runs scripts `01`–`05` and emits [`results/summary.json`](file:///Users/nethra/Documents/Leisure/Mathematics/formal-math/paper01_analysis_and_improvements/results/summary.json).
- [`REPORT.md`](file:///Users/nethra/Documents/Leisure/Mathematics/formal-math/paper01_analysis_and_improvements/REPORT.md) — Complete mathematical critique, proofs, and ablation tables.
- [`scripts/01_quantum_simulation.py`](file:///Users/nethra/Documents/Leisure/Mathematics/formal-math/paper01_analysis_and_improvements/scripts/01_quantum_simulation.py) — $\Gamma_{\mathrm{orth}}$ Hensel lifting (`30/30`), Cayley isomorphism (`4 <= i <= 9`: `50/50`), $k_0 \le 1$ gluing, Example 6.2 statevector simulation, Section 37 $W_i$ vs merged-$AB_1$ $W_i^{\mathrm{imp}}$, and Theorem I.4 $\Gamma_{2,8}$ homomorphism barrier.
- [`scripts/02_part1_part5_bounds.py`](file:///Users/nethra/Documents/Leisure/Mathematics/formal-math/paper01_analysis_and_improvements/scripts/02_part1_part5_bounds.py) — Part 1/5 copy-count ablation ladder (`2^{840.12}` / `2^{549.49}` $\to$ `2^{270.18}` at $m=1024$), classical/quantum crossovers, $\mathbb{Z}$LIP gains, Corollary 27.2 optimal shift (`4.444x` $q$ drop), and Proposition 28.4 width dominance.
- [`scripts/03_part3_constants_and_weyl.py`](file:///Users/nethra/Documents/Leisure/Mathematics/formal-math/paper01_analysis_and_improvements/scripts/03_part3_constants_and_weyl.py) — Lean-compatible Part 3 constant audit (`CM: 27,700,000` $\to$ `4,174`, `6,636.32x` reduction) and $O(\delta^2)$ exact `Fraction` proof of Lemma 20.13 sharpness.
- [`scripts/04_part2_mlwe_and_decoding.py`](file:///Users/nethra/Documents/Leisure/Mathematics/formal-math/paper01_analysis_and_improvements/scripts/04_part2_mlwe_and_decoding.py) — Proposition 12.7 pointwise-min bound, NIST ML-KEM/ML-DSA evaluation turning Paper 1's vacuous $p_1 > 1$ bounds into $p_1 + p_2 < 1$ across ML-DSA-44/65/87, Bernstein speedup (`103.62x` on Gaussians), and Section 11/13 list-size/width sharpenings.
- [`scripts/05_part4_ideals_dag.py`](file:///Users/nethra/Documents/Leisure/Mathematics/formal-math/paper01_analysis_and_improvements/scripts/05_part4_ideals_dag.py) — Algorithm 30.3 $G$-orbit DAG collapse across $S_3, D_8, D_{10}, D_{12}, D_{14}, S_4$ and concrete $K = \mathbb{Q}(\sqrt[3]{2}, \omega_3)$ $G$-equivariant transfer test (`max_err = 0.0`).
