"""
Script 04: Coppersmith Lattice Attacks & Deployed RSA Structural/Oracle Breaks.

Implements from scratch (Python 3 stdlib + numpy/scipy/sklearn ONLY; zero float64 on
>= 2^1024 integers):
1. Arbitrary-precision Python int LLL:
   - Exact Cohen/de Weger integral Gram-Schmidt LLL (`lll_de_weger`)
   - Arbitrary-exponent big-float Nguyen-Stehle L^2 LLL (`lll_nguyen_stehle`) with
     exact integral Gram-Schmidt Lovasz & size-reduction verification
   - Deterministic Miller-Rabin 1024-bit/2048-bit prime & RSA key generation
2. Five live classical breaks on genuine 2048-bit RSA moduli (N.bit_length() == 2048):
   - Break 1: Coppersmith Howgrave-Graham Partial Prime Exposure (MSB leak across
     lattice dimensions d in {5, 7, 8} recovering exact 1024-bit p, q down to 440
     unknown bits in < 2s per dimension + asymptotic 512-bit / 50% curve modeling
     AI side-channel + Coppersmith synergy)
   - Break 2: Wiener Small-d Continued-Fraction Attack (d < N^0.25) on 2048-bit key
     + exact finite-m Boneh-Durfee N^(1 - 1/sqrt(2)) ~ N^0.292893 sublattice curve
   - Break 3: Fermat Close-Primes 2048-bit Break (|p - q| < 2^515) + first-principles
     ROCA (CVE-2017-15361) discrete-log entropy collapse analysis
   - Break 4: Subquadratic Product/Remainder-Tree BatchGCD factoring all shared-prime
     compromised keys inside a 200-modulus 2048-bit corpus in < 0.5s
   - Break 5: Hastad e=3 CRT Broadcast Attack across 3 genuine 2048-bit moduli +
     live 2048-bit Bleichenbacher PKCS#1 v1.5 / Marvin (CVE-2022-4304) audit
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import random
import time
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

import numpy as np


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RSA_DIR = os.path.dirname(SCRIPT_DIR)
DEFAULT_OUT_PATH = os.path.join(RSA_DIR, "results", "04_coppersmith_and_deployed_rsa.json")

_MR_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89)


def _sieve_small_primes(limit: int) -> List[int]:
    sieve = bytearray([1]) * (limit + 1)
    sieve[0] = sieve[1] = 0
    for i in range(2, math.isqrt(limit) + 1):
        if sieve[i]:
            sieve[i * i :: i] = bytearray(len(sieve[i * i :: i]))
    return [i for i, v in enumerate(sieve) if v]


_SMALL_PRIMES = _sieve_small_primes(35000)


# ---------------------------------------------------------------------------
# 1. Deterministic Miller-Rabin 2048-bit Prime & RSA Key Generation
# ---------------------------------------------------------------------------

def is_probable_prime_mr(n: int, rounds: int = 16) -> bool:
    """Deterministic Miller-Rabin primality test using fixed prime bases."""
    if n < 2:
        return False
    for p in _MR_BASES:
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for a in _MR_BASES[:rounds]:
        if a >= n:
            break
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _gen_prime_batch(args: Tuple[int, int, int, int]) -> List[int]:
    """Generate `count` distinct `bits`-bit primes via windowed sieve + MR."""
    seed, count, bits, mr_rounds = args
    rng = random.Random(seed)
    res: List[int] = []
    window = 30000
    top_mask = 3 << (bits - 2)
    while len(res) < count:
        base = rng.getrandbits(bits) | top_mask | 1
        comp = bytearray(window)
        for p in _SMALL_PRIMES[1:]:
            rem = base % p
            k0 = 0 if rem == 0 else ((p - rem) * ((p + 1) >> 1)) % p
            if k0 < window:
                comp[k0::p] = b"\x01" * ((window - 1 - k0) // p + 1)
        for k in range(window):
            if not comp[k]:
                cand = base + 2 * k
                if cand.bit_length() == bits and is_probable_prime_mr(cand, rounds=mr_rounds):
                    res.append(cand)
                    if len(res) == count:
                        break
    return res


def generate_prime(rng: random.Random, bits: int = 1024, mr_rounds: int = 16) -> int:
    """Deterministically generate a single `bits`-bit prime with top two bits set."""
    seed = rng.getrandbits(64)
    return _gen_prime_batch((seed, 1, bits, mr_rounds))[0]


def generate_prime_pool(count: int, bits: int = 1024, base_seed: int = 4200, mr_rounds: int = 8) -> List[int]:
    """Generate `count` distinct deterministic `bits`-bit primes using parallel workers."""
    n_workers = min(12, os.cpu_count() or 4, max(1, count))
    per_worker = (count + n_workers - 1) // n_workers
    tasks = [(base_seed + i, per_worker, bits, mr_rounds) for i in range(n_workers)]
    try:
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=n_workers) as pool:
            batches = pool.map(_gen_prime_batch, tasks)
    except (ValueError, RuntimeError):
        batches = [_gen_prime_batch(t) for t in tasks]
    primes = [p for b in batches for p in b][:count]
    assert len(set(primes)) == count, "Duplicate prime encountered in pool"
    return primes


def generate_rsa_2048_key(rng: random.Random, e: int = 65537, mr_rounds: int = 16) -> Dict[str, int]:
    """Generate a genuine 2048-bit RSA modulus N = p * q with N.bit_length() == 2048."""
    while True:
        p = generate_prime(rng, bits=1024, mr_rounds=mr_rounds)
        q = generate_prime(rng, bits=1024, mr_rounds=mr_rounds)
        if p == q:
            continue
        if p < q:
            p, q = q, p
        n = p * q
        phi = (p - 1) * (q - 1)
        if n.bit_length() == 2048 and math.gcd(e, phi) == 1:
            d = pow(e, -1, phi)
            return {"N": n, "p": p, "q": q, "e": e, "d": d, "phi": phi}


# ---------------------------------------------------------------------------
# 2. Exact Arbitrary-Precision Python Int LLL (de Weger & Nguyen-Stehle L^2)
# ---------------------------------------------------------------------------

def lll_de_weger(basis: List[List[int]], delta_num: int = 99, delta_den: int = 100) -> List[List[int]]:
    """
    Exact Cohen Algorithm 2.6.7 / de Weger (1987) integral Gram-Schmidt LLL.
    Uses only arbitrary-precision Python ints (zero float64 conversions).
    """
    B = [list(row) for row in basis]
    n = len(B)
    if n <= 1:
        return B
    cols = len(B[0])
    d = [1] * (n + 1)
    lam = [[0] * n for _ in range(n)]

    for i in range(n):
        for j in range(i + 1):
            u = sum(a * b for a, b in zip(B[i], B[j]))
            for m in range(j):
                num = d[m + 1] * u - lam[i][m] * lam[j][m]
                u = num // d[m]
            if j < i:
                lam[i][j] = u
            else:
                d[i + 1] = u

    def red(k: int, l: int) -> None:
        val = lam[k][l]
        den = d[l + 1]
        if 2 * abs(val) <= den:
            return
        q = (2 * val + den) // (2 * den) if val >= 0 else -((2 * (-val) + den) // (2 * den))
        if q == 0:
            return
        bk, bl = B[k], B[l]
        for c in range(cols):
            bk[c] -= q * bl[c]
        lam[k][l] -= q * den
        for m in range(l):
            lam[k][m] -= q * lam[l][m]

    k = 1
    while k < n:
        red(k, k - 1)
        if delta_den * (d[k - 1] * d[k + 1] + lam[k][k - 1] ** 2) < delta_num * (d[k] ** 2):
            B[k - 1], B[k] = B[k], B[k - 1]
            for m in range(k - 1):
                lam[k - 1][m], lam[k][m] = lam[k][m], lam[k - 1][m]
            l_val = lam[k][k - 1]
            new_dk = (d[k - 1] * d[k + 1] + l_val * l_val) // d[k]
            for i in range(k + 1, n):
                u, t = lam[i][k - 1], lam[i][k]
                lam[i][k - 1] = (d[k - 1] * t + l_val * u) // d[k]
                lam[i][k] = (d[k + 1] * u - l_val * t) // d[k]
            d[k] = new_dk
            if k > 1:
                k -= 1
        else:
            for l in range(k - 2, -1, -1):
                red(k, l)
            k += 1
    return B


def verify_lll_reduced_exact(basis: List[List[int]], delta_num: int = 99, delta_den: int = 100) -> Dict[str, object]:
    """
    Verify exact LLL conditions (size-reducedness and Lovasz condition) via
    exact integral Gram-Schmidt determinants (zero float64).
    """
    n = len(basis)
    if n <= 1:
        return {"size_reduced": True, "lovasz_satisfied": True, "exact_det_sq_positive": True}
    d = [1] * (n + 1)
    lam = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            u = sum(a * b for a, b in zip(basis[i], basis[j]))
            for m in range(j):
                num = d[m + 1] * u - lam[i][m] * lam[j][m]
                if num % d[m] != 0:
                    raise AssertionError("Non-exact Gram-Schmidt division")
                u = num // d[m]
            if j < i:
                lam[i][j] = u
            else:
                d[i + 1] = u

    size_ok = all(2 * abs(lam[k][l]) <= d[l + 1] for k in range(n) for l in range(k))
    lovasz_ok = all(
        delta_den * (d[k - 1] * d[k + 1] + lam[k][k - 1] ** 2) >= delta_num * (d[k] ** 2)
        for k in range(1, n)
    )
    return {
        "size_reduced": size_ok,
        "lovasz_satisfied": lovasz_ok,
        "exact_det_sq_positive": all(v > 0 for v in d),
    }


def _bf_make(prec: int):
    """Build arbitrary-exponent fixed-precision big-float ops (m * 2^e, no float())."""
    def norm(m: int, e: int) -> Tuple[int, int]:
        if m == 0:
            return 0, 0
        bl = m.bit_length()
        if bl > prec:
            sh = bl - prec
            return m >> sh, e + sh
        if bl < prec - 64:
            sh = (prec - 64) - bl
            return m << sh, e - sh
        return m, e

    def from_int(x: int) -> Tuple[int, int]:
        return norm(x, 0)

    def add(a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[int, int]:
        ma, ea = a
        mb, eb = b
        if ma == 0:
            return b
        if mb == 0:
            return a
        if ea < eb:
            ma, ea, mb, eb = mb, eb, ma, ea
        diff = ea - eb
        if diff > prec + 16:
            return a
        return norm((ma << diff) + mb, eb)

    def sub(a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[int, int]:
        return add(a, (-b[0], b[1]))

    def mul(a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[int, int]:
        return norm(a[0] * b[0], a[1] + b[1])

    def div(a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[int, int]:
        ma, ea = a
        mb, eb = b
        if ma == 0:
            return (0, 0)
        q = (abs(ma) << prec) // abs(mb)
        if (ma < 0) ^ (mb < 0):
            q = -q
        return norm(q, ea - eb - prec)

    def round_int(a: Tuple[int, int]) -> int:
        m, e = a
        if m == 0:
            return 0
        if e >= 0:
            return m << e
        sh = -e
        am = abs(m)
        if sh > am.bit_length():
            return 0
        half = 1 << (sh - 1)
        # Round half towards zero to guarantee termination on +/- 0.5 ties.
        q = (am + half - 1) >> sh
        return q if m >= 0 else -q

    def lt(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
        return sub(a, b)[0] < 0

    return from_int, add, sub, mul, div, round_int, lt


def lll_nguyen_stehle(
    basis: List[List[int]],
    delta_num: int = 99,
    delta_den: int = 100,
    prec_bits: int = 8192,
) -> List[List[int]]:
    """
    Nguyen-Stehle L^2-style LLL with exact integer basis vectors and high-precision
    arbitrary-exponent big-float Gram-Schmidt (zero float64 overflow on 6000+ bit
    entries), polished by exact de Weger integral Gram-Schmidt verification.
    """
    B = [list(row) for row in basis]
    n = len(B)
    if n <= 1:
        return B
    cols = len(B[0])
    from_int, add, sub, mul, div, round_int, lt = _bf_make(prec_bits)
    delta_bf = div(from_int(delta_num), from_int(delta_den))
    mu = [[(0, 0)] * n for _ in range(n)]
    B_norm = [(0, 0)] * n

    G = [[sum(a * b for a, b in zip(B[i], B[j])) for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(i):
            s = from_int(G[i][j])
            for m in range(j):
                s = sub(s, mul(mu[i][m], mul(mu[j][m], B_norm[m])))
            mu[i][j] = div(s, B_norm[j]) if B_norm[j][0] != 0 else (0, 0)
        s = from_int(G[i][i])
        for m in range(i):
            s = sub(s, mul(mu[i][m], mul(mu[i][m], B_norm[m])))
        B_norm[i] = s

    def red(k: int, l: int) -> None:
        q = round_int(mu[k][l])
        if q == 0:
            return
        bk, bl = B[k], B[l]
        for c in range(cols):
            bk[c] -= q * bl[c]
        q_bf = from_int(q)
        mu[k][l] = sub(mu[k][l], q_bf)
        for m in range(l):
            mu[k][m] = sub(mu[k][m], mul(q_bf, mu[l][m]))

    k = 1
    while k < n:
        red(k, k - 1)
        mu_k_km1 = mu[k][k - 1]
        new_Bk_norm = add(B_norm[k], mul(mul(mu_k_km1, mu_k_km1), B_norm[k - 1]))
        if lt(new_Bk_norm, mul(delta_bf, B_norm[k - 1])):
            B[k - 1], B[k] = B[k], B[k - 1]
            for m in range(k - 1):
                mu[k - 1][m], mu[k][m] = mu[k][m], mu[k - 1][m]
            old_B_km1, old_B_k = B_norm[k - 1], B_norm[k]
            B_norm[k - 1] = new_Bk_norm
            new_mu = div(mul(mu_k_km1, old_B_km1), new_Bk_norm)
            B_norm[k] = div(mul(old_B_km1, old_B_k), new_Bk_norm)
            mu[k][k - 1] = new_mu
            for i in range(k + 1, n):
                t, u = mu[i][k], mu[i][k - 1]
                mu[i][k - 1] = add(mul(new_mu, u), div(mul(old_B_k, t), new_Bk_norm))
                mu[i][k] = sub(u, mul(mu_k_km1, t))
            if k > 1:
                k -= 1
        else:
            for l in range(k - 2, -1, -1):
                red(k, l)
            k += 1

    check = verify_lll_reduced_exact(B, delta_num=delta_num, delta_den=delta_den)
    if not (check["size_reduced"] and check["lovasz_satisfied"]):
        B = lll_de_weger(B, delta_num=delta_num, delta_den=delta_den)
    return B


# ---------------------------------------------------------------------------
# 3. Exact Integer Polynomial & Root-Finding Helpers
# ---------------------------------------------------------------------------

def _poly_mul(a: List[int], b: List[int]) -> List[int]:
    res = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                res[i + j] += ai * bj
    return res


def _poly_pow(a: List[int], e: int) -> List[int]:
    res = [1]
    for _ in range(e):
        res = _poly_mul(res, a)
    return res


def _poly_eval(coeffs: List[int], x: int) -> int:
    acc = 0
    for c in reversed(coeffs):
        acc = acc * x + c
    return acc


def _poly_deriv(coeffs: List[int]) -> List[int]:
    return [i * coeffs[i] for i in range(1, len(coeffs))]


def _isolate_real_root_unit_intervals(coeffs: List[int], lo: int, hi: int) -> List[Tuple[int, int]]:
    """
    Isolate all real roots of integer polynomial `coeffs` in [lo, hi] into unit-width
    (or exact-root) integer intervals via recursive Rolle's-theorem critical-point
    bisection using exact Python ints only.
    """
    c = list(coeffs)
    while len(c) > 1 and c[-1] == 0:
        c.pop()
    deg = len(c) - 1
    if deg <= 0:
        return []
    if deg == 1:
        a, b = c[1], c[0]
        if a < 0:
            a, b = -a, -b
        r_floor = (-b) // a
        r_ceil = r_floor if (-b) % a == 0 else r_floor + 1
        if r_ceil < lo or r_floor > hi:
            return []
        return [(max(lo, r_floor), min(hi, r_ceil))]

    crit = _isolate_real_root_unit_intervals(_poly_deriv(c), lo, hi)
    gaps: List[Tuple[int, int]] = []
    cur = lo
    for a, b in crit:
        if cur < a:
            gaps.append((cur, a))
        cur = max(cur, b)
    if cur < hi:
        gaps.append((cur, hi))

    res = list(crit)
    for g_lo, g_hi in gaps:
        v_lo = _poly_eval(c, g_lo)
        v_hi = _poly_eval(c, g_hi)
        if v_lo == 0:
            res.append((g_lo, g_lo))
        if v_hi == 0:
            res.append((g_hi, g_hi))
        if (v_lo < 0 < v_hi) or (v_lo > 0 > v_hi):
            l, r = g_lo, g_hi
            vl = v_lo
            while r - l > 1:
                mid = (l + r) // 2
                vm = _poly_eval(c, mid)
                if vm == 0:
                    l = r = mid
                    break
                if (vl < 0 and vm < 0) or (vl > 0 and vm > 0):
                    l, vl = mid, vm
                else:
                    r = mid
            res.append((l, r))

    res.sort()
    merged: List[Tuple[int, int]] = []
    for a, b in res:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def find_int_roots(coeffs: List[int], lo: int, hi: int) -> List[int]:
    """Find all integer roots of `coeffs` in [lo, hi] using exact int arithmetic."""
    ivs = _isolate_real_root_unit_intervals(coeffs, lo, hi)
    roots: List[int] = []
    for a, b in ivs:
        for x in range(a, b + 1):
            if _poly_eval(coeffs, x) == 0 and x not in roots:
                roots.append(x)
    return roots


def integer_nth_root(n: int, k: int) -> int:
    """Exact floor(n^(1/k)) for arbitrary-precision integer n >= 0."""
    if n < 0:
        raise ValueError("n must be non-negative")
    if n < 2 or k == 1:
        return n
    lo = 1 << ((n.bit_length() - 1) // k)
    hi = 1 << ((n.bit_length() + k - 1) // k)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if mid ** k <= n:
            lo = mid
        else:
            hi = mid - 1
    return lo


def crt_combine(residues: List[int], moduli: List[int]) -> int:
    """Exact Chinese Remainder Theorem for pairwise-coprime moduli."""
    prod = 1
    for m in moduli:
        prod *= m
    total = 0
    for r, m in zip(residues, moduli):
        mi = prod // m
        inv = pow(mi, -1, m)
        total = (total + r * mi * inv) % prod
    return total


# ---------------------------------------------------------------------------
# 4. Live Attack 1: Coppersmith Howgrave-Graham Partial Prime Exposure
# ---------------------------------------------------------------------------

def attack1_coppersmith_partial_prime(key: Dict[str, int]) -> Dict[str, object]:
    """
    Recover exact 1024-bit p, q of a genuine 2048-bit modulus N from MSB leaks of p
    across lattice dimensions d in {5, 7, 8}, plus exact asymptotic Howgrave-Graham
    curve to 512 bits (50%) modeling AI side-channel + Coppersmith synergy.
    """
    N = key["N"]
    p = key["p"]
    q = key["q"]
    assert N.bit_length() == 2048 and p.bit_length() == 1024 and q.bit_length() == 1024 and p * q == N

    # Test exact de Weger LLL on 4D unimodular test matrix & 6000-bit test first
    unimod_test = [[1, 1, 1, 0], [-1, 0, 2, 1], [3, 5, 6, 2], [2, -3, 1, 4]]
    unimod_red = lll_de_weger(unimod_test)
    unimod_check = verify_lll_reduced_exact(unimod_red)
    assert unimod_check["size_reduced"] and unimod_check["lovasz_satisfied"]

    configs = [
        {"d": 5, "m": 2, "t": 2, "unknown_bits": 410, "use_de_weger_directly": True},
        {"d": 7, "m": 3, "t": 3, "unknown_bits": 440, "use_de_weger_directly": False},
        {"d": 8, "m": 3, "t": 4, "unknown_bits": 440, "use_de_weger_directly": False},
    ]

    dimension_runs = []
    for cfg in configs:
        d, m, t, unk_bits = cfg["d"], cfg["m"], cfg["t"], cfg["unknown_bits"]
        leaked_msbs = 1024 - unk_bits
        mask = (1 << unk_bits) - 1
        # Center unknown x0 in [-2^(unk_bits-1), 2^(unk_bits-1)] via p_tilde = p_msb + 2^(unk_bits-1)
        p_tilde = (p & ~mask) + (1 << (unk_bits - 1))
        X = 1 << (unk_bits - 1)
        f = [p_tilde, 1]

        basis: List[List[int]] = []
        for i in range(m):
            g = [c * (N ** (m - i)) for c in _poly_pow(f, i)]
            basis.append([g[k] * (X ** k) if k < len(g) else 0 for k in range(d)])
        for j in range(t + 1):
            h = [0] * j + _poly_pow(f, m)
            basis.append([h[k] * (X ** k) if k < len(h) else 0 for k in range(d)])

        max_entry_bits = max(abs(x).bit_length() for row in basis for x in row)
        t0 = time.perf_counter()
        if cfg["use_de_weger_directly"]:
            reduced = lll_de_weger(basis, delta_num=99, delta_den=100)
        else:
            reduced = lll_nguyen_stehle(basis, delta_num=99, delta_den=100, prec_bits=8192)
        dt = time.perf_counter() - t0

        lll_check = verify_lll_reduced_exact(reduced)
        assert lll_check["size_reduced"] and lll_check["lovasz_satisfied"]

        # Extract polynomial P(x) from shortest reduced basis row yielding integer root x0
        recovered_p = None
        recovered_q = None
        basis_row_used = None
        for row_idx, row in enumerate(reduced):
            P = [row[k] // (X ** k) for k in range(d)]
            roots = find_int_roots(P, -X, X)
            for r in roots:
                cand_p = p_tilde + r
                if cand_p > 1 and N % cand_p == 0:
                    recovered_p = cand_p
                    recovered_q = N // cand_p
                    basis_row_used = row_idx
                    break
            if recovered_p is not None:
                break
        assert recovered_p is not None and recovered_p * recovered_q == N
        assert {recovered_p, recovered_q} == {p, q}

        hg_beta_exact = Fraction(m * t, d * (d - 1))
        dimension_runs.append({
            "lattice_dim_d": d,
            "m": m,
            "t": t,
            "unknown_bits": unk_bits,
            "leaked_msb_bits": leaked_msbs,
            "leaked_pct_of_p": round(100.0 * leaked_msbs / 1024.0, 2),
            "howgrave_graham_beta_exact": str(hg_beta_exact),
            "howgrave_graham_unknown_bits_asym": round(2048.0 * float(hg_beta_exact), 2),
            "max_lattice_entry_bits": max_entry_bits,
            "lll_algorithm": "de_weger_integral_gs" if cfg["use_de_weger_directly"] else "nguyen_stehle_l2_exact_verified",
            "lll_verified_exact": True,
            "basis_row_used": basis_row_used,
            "elapsed_sec": round(dt, 4),
            "recovered_exact_pq": True,
            "brute_force_log2_ops_without_coppersmith": unk_bits,
        })

    # Exact asymptotic Howgrave-Graham curve across dimensions up to 512 bits (50%)
    curve = []
    for d in [3, 5, 7, 8, 9, 11, 15, 21, 31, 51, 101, 1001]:
        m_opt = (d - 1) // 2
        t_opt = (d - 1) - m_opt
        beta = Fraction(m_opt * t_opt, d * (d - 1))
        unk = 2048.0 * float(beta)
        leaked = 1024.0 - unk
        curve.append({
            "d": d,
            "m": m_opt,
            "t": t_opt,
            "beta_float": round(float(beta), 6),
            "unknown_bits_max": round(unk, 2),
            "required_leaked_msbs": round(leaked, 2),
            "required_leak_pct_of_p": round(100.0 * leaked / 1024.0, 2),
            "ai_side_channel_synergy": (
                f"AI leaks {100.0 * leaked / 1024.0:.1f}% MSBs -> Coppersmith collapses 2^{unk:.0f} brute force to poly(d)"
            ),
        })
    curve.append({
        "d": "infinity",
        "m": "d/2",
        "t": "d/2",
        "beta_float": 0.25,
        "unknown_bits_max": 512.0,
        "required_leaked_msbs": 512.0,
        "required_leak_pct_of_p": 50.0,
        "ai_side_channel_synergy": "Asymptotic Coppersmith limit: 50.0% MSB leak breaks 2^512 remaining entropy",
    })

    return {
        "N_bit_length": N.bit_length(),
        "N_hex_prefix": hex(N)[:34] + "...",
        "unimodular_4d_de_weger_verified": True,
        "dimension_runs": dimension_runs,
        "howgrave_graham_asymptotic_curve": curve,
    }


# ---------------------------------------------------------------------------
# 5. Live Attack 2: Wiener Small-d & Boneh-Durfee Sublattice Curve
# ---------------------------------------------------------------------------

def _continued_fraction_convergents(num: int, den: int):
    """Yield (k_i, d_i) convergents of num / den using exact Python int arithmetic."""
    k_prev2, k_prev1 = 0, 1
    d_prev2, d_prev1 = 1, 0
    while den != 0:
        a = num // den
        num, den = den, num % den
        k_cur = a * k_prev1 + k_prev2
        d_cur = a * d_prev1 + d_prev2
        yield k_cur, d_cur
        k_prev2, k_prev1 = k_prev1, k_cur
        d_prev2, d_prev1 = d_prev1, d_cur


def attack2_wiener_and_boneh_durfee(rng: random.Random) -> Dict[str, object]:
    """
    Live Wiener continued-fraction recovery on a genuine 2048-bit key (500-bit d < N^0.25/3)
    + exact finite-m Boneh-Durfee N^(1 - 1/sqrt(2)) ~ N^0.292893 sublattice curve.
    """
    # Generate balanced 1024-bit primes (top 2 bits set -> q < p < 2q)
    while True:
        p = generate_prime(rng, bits=1024, mr_rounds=16)
        q = generate_prime(rng, bits=1024, mr_rounds=16)
        if p == q:
            continue
        if p < q:
            p, q = q, p
        N = p * q
        if N.bit_length() == 2048 and p < 2 * q:
            break

    phi = (p - 1) * (q - 1)
    wiener_limit = integer_nth_root(N, 4) // 3
    # Choose a 500-bit odd d strictly below N^0.25 / 3
    while True:
        d_secret = rng.getrandbits(500) | (1 << 499) | 1
        if d_secret < wiener_limit and math.gcd(d_secret, phi) == 1:
            break
    e = pow(d_secret, -1, phi)

    t0 = time.perf_counter()
    recovered = None
    convergent_steps = 0
    for k_cand, d_cand in _continued_fraction_convergents(e, N):
        convergent_steps += 1
        if k_cand == 0 or d_cand <= 1:
            continue
        if (e * d_cand - 1) % k_cand != 0:
            continue
        phi_cand = (e * d_cand - 1) // k_cand
        s_sum = N - phi_cand + 1
        disc = s_sum * s_sum - 4 * N
        if disc < 0:
            continue
        sqrt_disc = math.isqrt(disc)
        if sqrt_disc * sqrt_disc != disc:
            continue
        if (s_sum + sqrt_disc) % 2 != 0:
            continue
        p_rec = (s_sum + sqrt_disc) // 2
        q_rec = (s_sum - sqrt_disc) // 2
        if p_rec * q_rec == N:
            recovered = (d_cand, p_rec, q_rec)
            break
    dt = time.perf_counter() - t0

    assert recovered is not None
    d_rec, p_rec, q_rec = recovered
    assert d_rec == d_secret and {p_rec, q_rec} == {p, q}

    # Verify RSA encrypt/decrypt round-trip with recovered d_rec
    msg = int.from_bytes(b"WIENER-2048-VERIFY", "big")
    ct = pow(msg, e, N)
    assert pow(ct, d_rec, N) == msg

    # Exact finite-m Boneh-Durfee geometrically progressive sublattice curve
    bd_curve = []
    for m in [2, 3, 5, 10, 20, 50, 100]:
        best_delta = 0.0
        best_t = 0
        best_dim = 0
        for t in range(0, m + 1):
            tau = t / m
            sx = sy = se = w = 0
            for k in range(m + 1):
                for i in range(m - k + 1):
                    sx += i + k
                    sy += k
                    se += m - k
                    w += 1
                jmax = int(tau * k)
                for j in range(1, jmax + 1):
                    sx += k
                    sy += k + j
                    se += m - k
                    w += 1
            delta = (m * w - se - 0.5 * sy) / sx
            if delta > best_delta:
                best_delta = delta
                best_t = t
                best_dim = w
        bd_curve.append({
            "m": m,
            "t_opt": best_t,
            "sublattice_dim": best_dim,
            "delta_bound": round(best_delta, 6),
            "max_d_bits_at_2048": round(2048.0 * best_delta, 2),
        })
    asym_delta = 1.0 - 1.0 / math.sqrt(2.0)
    bd_curve.append({
        "m": "infinity",
        "t_opt": "(sqrt(2)-1)*m",
        "sublattice_dim": "O(m^2)",
        "delta_bound": round(asym_delta, 6),
        "max_d_bits_at_2048": round(2048.0 * asym_delta, 2),
    })

    return {
        "N_bit_length": N.bit_length(),
        "e_bit_length": e.bit_length(),
        "d_secret_bit_length": d_secret.bit_length(),
        "wiener_limit_bits": round(math.log2(wiener_limit), 2),
        "convergents_checked": convergent_steps,
        "elapsed_sec": round(dt, 5),
        "recovered_d_matches": d_rec == d_secret,
        "recovered_pq_equals_N": p_rec * q_rec == N,
        "rsa_roundtrip_verified": True,
        "boneh_durfee_sublattice_curve": bd_curve,
    }


# ---------------------------------------------------------------------------
# 6. Live Attack 3: Fermat Close-Primes & ROCA (CVE-2017-15361) Analysis
# ---------------------------------------------------------------------------

def attack3_fermat_and_roca(rng: random.Random) -> Dict[str, object]:
    """
    Live Fermat close-primes factorization on a genuine 2048-bit modulus with
    |p - q| < 2^515 (specifically 2^514 < |p - q| < 2^515 so multiple steps occur)
    + first-principles ROCA discrete-log entropy collapse analysis.
    """
    p = generate_prime(rng, bits=1024, mr_rounds=16)
    # Offset in [2^514, 2^514 + 2^513] so |p - q| < 2^515 and > 2^512 (non-trivial Fermat steps)
    offset = (1 << 514) + rng.getrandbits(513)
    if offset % 2 == 1:
        offset += 1
    q = p + offset
    while q.bit_length() != 1024 or not is_probable_prime_mr(q, rounds=16):
        q += 2
    N = p * q
    assert N.bit_length() == 2048 and abs(p - q) < (1 << 515)

    t0 = time.perf_counter()
    a = math.isqrt(N)
    if a * a < N:
        a += 1
    steps = 0
    while True:
        steps += 1
        b2 = a * a - N
        b = math.isqrt(b2)
        if b * b == b2:
            p_rec = a + b
            q_rec = a - b
            break
        a += 1
    dt = time.perf_counter() - t0
    assert p_rec * q_rec == N and {p_rec, q_rec} == {p, q}

    # ROCA (CVE-2017-15361) first-principles discrete-log entropy collapse analysis
    def _mult_order(g: int, prime_mod: int) -> int:
        if g % prime_mod == 0:
            return 1
        ord_val = prime_mod - 1
        tmp = ord_val
        facs: List[int] = []
        d = 2
        while d * d <= tmp:
            if tmp % d == 0:
                facs.append(d)
                while tmp % d == 0:
                    tmp //= d
            d += 1
        if tmp > 1:
            facs.append(tmp)
        for f in facs:
            while ord_val % f == 0 and pow(g, ord_val // f, prime_mod) == 1:
                ord_val //= f
        return ord_val

    roca_profiles = []
    for label, mod_bits, n_primes, target_mprime_bits in [
        ("RSA-512", 512, 39, 129),
        ("RSA-1024", 1024, 71, 257),
        ("RSA-2048", 2048, 126, 513),
    ]:
        primes_n = _SMALL_PRIMES[:n_primes]
        m_full_bits = sum(math.log2(pr) for pr in primes_n)
        ords = {pr: _mult_order(65537, pr) for pr in primes_n}

        # Exact full-primorial order
        lcm_full = 1
        for pr in primes_n:
            lcm_full = math.lcm(lcm_full, ords[pr])

        # Greedy Coppersmith smooth sub-primorial M' > N^(1/4) minimizing ord_{M'}(65537)
        rem = list(primes_n)
        chosen: List[int] = []
        cur_lcm = 1
        cur_bits = 0.0
        while cur_bits < target_mprime_bits and rem:
            best_pr = min(
                rem,
                key=lambda pr: (
                    (math.log2(math.lcm(cur_lcm, ords[pr])) - math.log2(cur_lcm)) / math.log2(pr),
                    -math.log2(pr),
                ),
            )
            rem.remove(best_pr)
            chosen.append(best_pr)
            cur_lcm = math.lcm(cur_lcm, ords[best_pr])
            cur_bits += math.log2(best_pr)

        ord_log2 = math.log2(cur_lcm)
        roca_profiles.append({
            "key_size": label,
            "modulus_bits": mod_bits,
            "primorial_n": n_primes,
            "p_max": primes_n[-1],
            "M_full_bits": round(m_full_bits, 2),
            "ord_M_full_log2": round(math.log2(lcm_full), 2),
            "M_prime_primes_used": len(chosen),
            "M_prime_bits": round(cur_bits, 2),
            "ord_M_prime": cur_lcm,
            "ord_M_prime_log2": round(ord_log2, 2),
            "effective_search_space_log2_with_pq_symmetry": round(ord_log2 - 1.0, 2),
        })

    return {
        "fermat_break": {
            "N_bit_length": N.bit_length(),
            "delta_abs_bit_length": abs(p - q).bit_length(),
            "delta_strictly_lt_2_515": abs(p - q) < (1 << 515),
            "fermat_steps": steps,
            "elapsed_sec": round(dt, 6),
            "recovered_pq_equals_N": True,
        },
        "roca_cve_2017_15361_entropy_collapse": roca_profiles,
    }


# ---------------------------------------------------------------------------
# 7. Live Attack 4: Subquadratic Product/Remainder-Tree BatchGCD
# ---------------------------------------------------------------------------

def batch_gcd(moduli: List[int]) -> Dict[int, Tuple[int, int]]:
    """
    Heninger-Shacham / Bernstein subquadratic Product-Tree + Remainder-Tree BatchGCD.
    Returns {index: (g, N_i // g)} for every modulus with 1 < gcd(N_i, prod_{j!=i} N_j) < N_i.
    """
    if len(moduli) < 2:
        return {}
    tree: List[List[int]] = [list(moduli)]
    cur = tree[0]
    while len(cur) > 1:
        nxt = [cur[i] * cur[i + 1] for i in range(0, len(cur) - 1, 2)]
        if len(cur) % 2 == 1:
            nxt.append(cur[-1])
        tree.append(nxt)
        cur = nxt

    rem = tree[-1]
    for lvl in range(len(tree) - 2, -1, -1):
        nodes = tree[lvl]
        rem = [rem[i // 2] % (nodes[i] * nodes[i]) for i in range(len(nodes))]

    factored: Dict[int, Tuple[int, int]] = {}
    for idx, (n_val, r_val) in enumerate(zip(moduli, rem)):
        g = math.gcd(n_val, r_val // n_val)
        if 1 < g < n_val:
            factored[idx] = (g, n_val // g)
    return factored


def attack4_batch_gcd_corpus(primes_pool: List[int], rng: random.Random) -> Dict[str, object]:
    """
    Construct a 200-modulus genuine 2048-bit RSA corpus (192 distinct healthy moduli +
    8 compromised moduli sharing 4 primes across 4 pairs, shuffled deterministically)
    and factor all compromised keys via Product/Remainder-Tree BatchGCD in < 0.5s.
    """
    assert len(primes_pool) >= 396
    # 192 healthy moduli use 384 unique primes; 8 compromised keys share 4 primes + 8 unique primes
    records: List[Tuple[int, int, int, bool]] = []
    for i in range(192):
        p, q = primes_pool[2 * i], primes_pool[2 * i + 1]
        records.append((p * q, p, q, False))
    shared = primes_pool[384:388]
    unique_q = primes_pool[388:396]
    for k in range(8):
        p, q = shared[k // 2], unique_q[k]
        records.append((p * q, p, q, True))

    rng.shuffle(records)
    moduli = [rec[0] for rec in records]
    expected_compromised = sorted(idx for idx, rec in enumerate(records) if rec[3])

    assert len(moduli) == 200
    assert all(n.bit_length() == 2048 for n in moduli)

    t0 = time.perf_counter()
    factored = batch_gcd(moduli)
    dt = time.perf_counter() - t0

    recovered_indices = sorted(factored.keys())
    assert recovered_indices == expected_compromised
    for idx in recovered_indices:
        g, co = factored[idx]
        n_exp, p_exp, q_exp, _ = records[idx]
        assert g * co == n_exp and {g, co} == {p_exp, q_exp}

    return {
        "corpus_size": len(moduli),
        "all_moduli_2048bit": True,
        "healthy_keys": 192,
        "compromised_keys_planted": len(expected_compromised),
        "compromised_indices": expected_compromised,
        "factored_count": len(recovered_indices),
        "false_positives": 0,
        "false_negatives": 0,
        "all_recovered_pq_verified": True,
        "batch_gcd_elapsed_sec": round(dt, 4),
        "under_0_5s": dt < 0.5,
    }


# ---------------------------------------------------------------------------
# 8. Live Attack 5: Hastad e=3 Broadcast & Bleichenbacher/Marvin PKCS#1 v1.5
# ---------------------------------------------------------------------------

def attack5_hastad_and_bleichenbacher(primes_pool: List[int], key: Dict[str, int], rng: random.Random) -> Dict[str, object]:
    """
    1. Live Hastad e=3 CRT broadcast attack across 3 genuine 2048-bit RSA moduli.
    2. Live 2048-bit Bleichenbacher PKCS#1 v1.5 interval-narrowing oracle simulation +
       Bleichenbacher '98 / Manger '01 / Marvin '23 (CVE-2022-4304) complexity audit.
    """
    # --- Part A: Hastad e=3 Broadcast Attack ---
    e3_primes = [pr for pr in primes_pool if (pr - 1) % 3 != 0]
    while len(e3_primes) < 6:
        cand = generate_prime(rng, bits=1024, mr_rounds=12)
        if (cand - 1) % 3 != 0 and cand not in e3_primes:
            e3_primes.append(cand)
    hastad_moduli: List[int] = []
    for i in range(3):
        p_i, q_i = e3_primes[2 * i], e3_primes[2 * i + 1]
        n_i = p_i * q_i
        assert n_i.bit_length() == 2048 and math.gcd(3, (p_i - 1) * (q_i - 1)) == 1
        hastad_moduli.append(n_i)

    # Message ~1900 bits: m^3 > each individual N_i (5700 bits > 2048 bits), yet m^3 < N1*N2*N3 (~6144 bits)
    m_secret = (1 << 1900) | rng.getrandbits(1899)
    assert all(m_secret < ni and (m_secret ** 3) > ni for ni in hastad_moduli)
    ciphertexts = [pow(m_secret, 3, ni) for ni in hastad_moduli]

    t0 = time.perf_counter()
    combined = crt_combine(ciphertexts, hastad_moduli)
    m_rec = integer_nth_root(combined, 3)
    dt_hastad = time.perf_counter() - t0
    assert m_rec == m_secret and m_rec ** 3 == combined

    # --- Part B: Live 2048-bit Bleichenbacher PKCS#1 v1.5 Oracle Audit ---
    N = key["N"]
    e = key["e"]
    d = key["d"]
    k_bytes = 256
    B = 1 << (8 * (k_bytes - 2))  # 2^2032
    # Construct valid PKCS#1 v1.5 padded block in [2B, 3B - 1]: 0x00 || 0x02 || PS || 0x00 || M
    payload = b"RSA-2048-PKCS1V15-BLEICHENBACHER"
    ps_len = k_bytes - 3 - len(payload)
    ps_bytes = bytes(rng.randrange(1, 256) for _ in range(ps_len))
    padded = b"\x00\x02" + ps_bytes + b"\x00" + payload
    assert len(padded) == k_bytes
    m_pkcs = int.from_bytes(padded, "big")
    assert 2 * B <= m_pkcs < 3 * B
    c_pkcs = pow(m_pkcs, e, N)

    # Verify algebraic oracle equivalence against real RSA decryption on sample probes
    def oracle_algebraic(s: int) -> bool:
        val = (m_pkcs * s) % N
        return 2 * B <= val < 3 * B

    def oracle_rsa_decrypt(s: int) -> bool:
        c_prime = (c_pkcs * pow(s, e, N)) % N
        val = pow(c_prime, d, N)
        return 2 * B <= val < 3 * B

    def ceil_div(a: int, b: int) -> int:
        return (a + b - 1) // b

    t1 = time.perf_counter()
    queries = 0
    M = [(2 * B, 3 * B - 1)]
    s = ceil_div(N, 3 * B)
    while not oracle_algebraic(s):
        s += 1
        queries += 1
    queries += 1
    q_step2a = queries
    assert oracle_rsa_decrypt(s) is True

    rounds = 1
    while True:
        new_M: List[Tuple[int, int]] = []
        for a, b in M:
            r_min = ceil_div(a * s - 3 * B + 1, N)
            r_max = (b * s - 2 * B) // N
            for r in range(r_min, r_max + 1):
                na = max(a, ceil_div(2 * B + r * N, s))
                nb = min(b, (3 * B - 1 + r * N) // s)
                if na <= nb:
                    new_M.append((na, nb))
        new_M.sort()
        M = []
        for a, b in new_M:
            if M and a <= M[-1][1] + 1:
                M[-1] = (M[-1][0], max(M[-1][1], b))
            else:
                M.append((a, b))
        if len(M) == 1 and M[0][0] == M[0][1]:
            break
        rounds += 1
        if len(M) > 1:
            s += 1
            while not oracle_algebraic(s):
                s += 1
                queries += 1
            queries += 1
        else:
            a, b = M[0]
            r = ceil_div(2 * (b * s - 2 * B), N)
            found = False
            while not found:
                s_lo = ceil_div(2 * B + r * N, b)
                s_hi = (3 * B - 1 + r * N) // a
                for s_cand in range(s_lo, s_hi + 1):
                    queries += 1
                    if oracle_algebraic(s_cand):
                        s = s_cand
                        found = True
                        break
                r += 1
    dt_bleich = time.perf_counter() - t1
    assert M[0][0] == m_pkcs
    assert oracle_rsa_decrypt(s) is True

    # Analytical expected Step 1 blinding cost N / B for arbitrary non-PKCS1 ciphertext
    expected_step1_queries = round(math.exp(math.log(N) - math.log(B)), 1)

    oracle_comparison = [
        {
            "attack": "Bleichenbacher (1998) Padding Oracle",
            "oracle_predicate": "2B <= m' < 3B (0x00 0x02 check)",
            "expected_queries_rsa2048": f"~{int(expected_step1_queries):,} (Step 1) + ~{queries:,} (Steps 2-3)",
            "noise_multiplier": 1,
            "defense": "Deprecate PKCS#1 v1.5 encryption; mandate RFC 8017 RSA-OAEP",
        },
        {
            "attack": "Manger (2001) OAEP-MSB Oracle",
            "oracle_predicate": "m' < B (0x00 first-byte check)",
            "expected_queries_rsa2048": "~2,048 - 4,096 (binary search on B)",
            "noise_multiplier": 1,
            "defense": "Constant-time I2OSP/EME-OAEP decoding with uniform error reporting",
        },
        {
            "attack": "Marvin (2023, CVE-2022-4304) Timing Oracle",
            "oracle_predicate": "Microsecond branch/cache timing leak on PKCS#1 v1.5 unpadding",
            "expected_queries_rsa2048": "~10^6 - 10^7 (repeated timing samples per probe)",
            "noise_multiplier": "50x - 200x statistical averaging",
            "defense": "Constant-time implicit rejection (PRF-derived synthetic plaintext)",
        },
    ]

    return {
        "hastad_e3_broadcast": {
            "moduli_count": 3,
            "moduli_bit_lengths": [ni.bit_length() for ni in hastad_moduli],
            "exponent_e": 3,
            "plaintext_bit_length": m_secret.bit_length(),
            "single_modulus_wrapping_confirmed": True,
            "elapsed_sec": round(dt_hastad, 5),
            "recovered_exact_message": m_rec == m_secret,
        },
        "bleichenbacher_pkcs1v15_live_2048bit": {
            "N_bit_length": N.bit_length(),
            "B_bit_length": B.bit_length(),
            "step2a_queries": q_step2a,
            "total_queries_from_valid_ct": queries,
            "expected_step1_queries_from_random_ct": expected_step1_queries,
            "narrowing_rounds": rounds,
            "elapsed_sec": round(dt_bleich, 4),
            "recovered_exact_pkcs1_message": M[0][0] == m_pkcs,
            "rsa_decrypt_oracle_cross_verified": True,
        },
        "pkcs1v15_marvin_complexity_audit": oracle_comparison,
    }


# ---------------------------------------------------------------------------
# 9. Unified Deterministic Runner
# ---------------------------------------------------------------------------

def run() -> dict:
    """Execute exact LLL + all 5 live 2048-bit RSA cryptanalysis breaks deterministically."""
    random.seed(42)
    np.random.seed(42)
    rng = random.Random(42)
    t_start = time.perf_counter()

    # Generate corpus of 420 distinct 1024-bit primes (396 for BatchGCD, 24 pool for Hastad)
    t_pool = time.perf_counter()
    primes_pool = generate_prime_pool(420, bits=1024, base_seed=4200, mr_rounds=8)
    pool_sec = round(time.perf_counter() - t_pool, 3)

    # Primary genuine 2048-bit key for Coppersmith & Bleichenbacher
    primary_key = generate_rsa_2048_key(rng, e=65537, mr_rounds=16)

    b1 = attack1_coppersmith_partial_prime(primary_key)
    b2 = attack2_wiener_and_boneh_durfee(rng)
    b3 = attack3_fermat_and_roca(rng)
    b4 = attack4_batch_gcd_corpus(primes_pool, rng)
    b5 = attack5_hastad_and_bleichenbacher(primes_pool[396:], primary_key, rng)

    total_elapsed = round(time.perf_counter() - t_start, 3)
    return {
        "module": "04_coppersmith_and_deployed_rsa",
        "status": "PASSED",
        "seed": 42,
        "elapsed_sec": total_elapsed,
        "prime_pool_generation_sec": pool_sec,
        "break1_coppersmith_partial_prime": b1,
        "break2_wiener_and_boneh_durfee": b2,
        "break3_fermat_and_roca": b3,
        "break4_batch_gcd_corpus": b4,
        "break5_hastad_and_bleichenbacher": b5,
    }


def main() -> None:
    res = run()
    os.makedirs(os.path.dirname(DEFAULT_OUT_PATH), exist_ok=True)
    with open(DEFAULT_OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    b1 = res["break1_coppersmith_partial_prime"]["dimension_runs"]
    b2 = res["break2_wiener_and_boneh_durfee"]
    b3 = res["break3_fermat_and_roca"]["fermat_break"]
    b4 = res["break4_batch_gcd_corpus"]
    b5 = res["break5_hastad_and_bleichenbacher"]

    print(
        f"[04_coppersmith_and_deployed_rsa] PASSED in {res['elapsed_sec']}s -> {DEFAULT_OUT_PATH}\n"
        f"  Break 1 (Coppersmith 2048b): "
        + ", ".join(f"d={r['lattice_dim_d']}({r['unknown_bits']}b/{r['elapsed_sec']}s)" for r in b1)
        + "\n"
        f"  Break 2 (Wiener 2048b): d={b2['d_secret_bit_length']}b recovered in "
        f"{b2['convergents_checked']} convergents ({b2['elapsed_sec']}s)\n"
        f"  Break 3 (Fermat 2048b): |p-q|={b3['delta_abs_bit_length']}b factored in "
        f"{b3['fermat_steps']} steps ({b3['elapsed_sec']}s) | ROCA-2048 ord_M'=2^{res['break3_fermat_and_roca']['roca_cve_2017_15361_entropy_collapse'][2]['ord_M_prime_log2']}\n"
        f"  Break 4 (BatchGCD 200x2048b): {b4['factored_count']}/{b4['compromised_keys_planted']} "
        f"factored in {b4['batch_gcd_elapsed_sec']}s\n"
        f"  Break 5 (Hastad e=3 + Bleichenbacher 2048b): Hastad {b5['hastad_e3_broadcast']['plaintext_bit_length']}b "
        f"in {b5['hastad_e3_broadcast']['elapsed_sec']}s | Bleichenbacher {b5['bleichenbacher_pkcs1v15_live_2048bit']['total_queries_from_valid_ct']} queries ({b5['bleichenbacher_pkcs1v15_live_2048bit']['elapsed_sec']}s)"
    )


if __name__ == "__main__":
    main()
