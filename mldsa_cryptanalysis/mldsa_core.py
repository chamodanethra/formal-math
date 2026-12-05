"""
Pure-Python stdlib FIPS 204 (ML-DSA) reference engine for cryptanalysis & invariant verification.

Implements:
- Exact FIPS 204 parameters for ML-DSA-44, ML-DSA-65, ML-DSA-87, plus scaled ML-DSA-TOY-32.
- General power-of-two Cooley-Tukey NTT / Gentleman-Sande INTT mod q = 8380417 (n | 256).
- Exact Power2Round, Decompose, HighBits, LowBits, MakeHint, UseHint (Algorithms 35-40).
- Canonical HintBitPack / HintBitUnpack (strict FIPS 204 vs permissive negative-test decoder).
- SHAKE-256 domain-separated KeyGen, hedged Sign (with rejection stats), and strict Verify.
- Pure black-box unwrapped observable Y_{i,j} = mod_pm(v_{i,j} - UseHint(h_{i,j}, v_{i,j}) * 2*gamma2, q).
"""

from __future__ import annotations

import hashlib
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

Q = 8380417  # 2^23 - 2^13 + 1
ZETA_256 = 1753  # primitive 512th root of unity mod Q


@dataclass(frozen=True)
class MLDSAParams:
    name: str
    n: int
    q: int
    d: int
    k: int
    l: int
    eta: int
    tau: int
    gamma1: int
    gamma2: int
    omega: int
    lam: int  # NIST security category target bits (128, 192, 256)
    c_tilde_bytes: int
    pk_bytes: int
    sig_bytes: int

    @property
    def beta(self) -> int:
        return self.tau * self.eta

    @property
    def m_buckets(self) -> int:
        return (self.q - 1) // (2 * self.gamma2)


PARAMS: Dict[str, MLDSAParams] = {
    "ML-DSA-44": MLDSAParams(
        name="ML-DSA-44",
        n=256,
        q=Q,
        d=13,
        k=4,
        l=4,
        eta=2,
        tau=39,
        gamma1=1 << 17,       # 131072
        gamma2=(Q - 1) // 88, # 95232, m = 44
        omega=80,
        lam=128,
        c_tilde_bytes=32,
        pk_bytes=1312,
        sig_bytes=2420,
    ),
    "ML-DSA-65": MLDSAParams(
        name="ML-DSA-65",
        n=256,
        q=Q,
        d=13,
        k=6,
        l=5,
        eta=4,
        tau=49,
        gamma1=1 << 19,       # 524288
        gamma2=(Q - 1) // 32, # 261888, m = 16
        omega=55,
        lam=192,
        c_tilde_bytes=48,
        pk_bytes=1952,
        sig_bytes=3309,
    ),
    "ML-DSA-87": MLDSAParams(
        name="ML-DSA-87",
        n=256,
        q=Q,
        d=13,
        k=8,
        l=7,
        eta=2,
        tau=60,
        gamma1=1 << 19,       # 524288
        gamma2=(Q - 1) // 32, # 261888, m = 16
        omega=75,
        lam=256,
        c_tilde_bytes=64,
        pk_bytes=2592,
        sig_bytes=4627,
    ),
    # Scaled parameter set preserving exact modulus Q and ring structure X^32 + 1
    # Used for rapid full-convergence integer t0 recovery & exact GF(q) linear-algebra verification.
    "ML-DSA-TOY-32": MLDSAParams(
        name="ML-DSA-TOY-32",
        n=32,
        q=Q,
        d=7,                   # |t0| <= 64, |c*t0| <= 9*64 = 576 < gamma2
        k=2,
        l=2,
        eta=2,
        tau=9,
        gamma1=1 << 17,        # 131072
        gamma2=1024,           # (Q - 1) / (2 * 1024) = 4092 exact integer
        omega=24,
        lam=128,
        c_tilde_bytes=32,
        pk_bytes=256,
        sig_bytes=512,
    ),
}


# ---------------------------------------------------------------------------
# NTT Tables & Ring Arithmetic over Z_q[X]/(X^n + 1)
# ---------------------------------------------------------------------------

def _bitrev(x: int, bits: int) -> int:
    res = 0
    for _ in range(bits):
        res = (res << 1) | (x & 1)
        x >>= 1
    return res


_NTT_CACHE: Dict[int, Tuple[List[int], int]] = {}


def _get_ntt_tables(n: int) -> Tuple[List[int], int]:
    if n not in _NTT_CACHE:
        assert n & (n - 1) == 0 and 2 <= n <= 256 and 256 % n == 0
        logn = n.bit_length() - 1
        zeta_n = pow(ZETA_256, 256 // n, Q)
        zetas = [pow(zeta_n, _bitrev(k, logn), Q) for k in range(n)]
        inv_n = pow(n, Q - 2, Q)
        _NTT_CACHE[n] = (zetas, inv_n)
    return _NTT_CACHE[n]


def ntt(a: List[int]) -> List[int]:
    """Forward NTT matching FIPS 204 Algorithm 41 (Cooley-Tukey)."""
    n = len(a)
    zetas, _ = _get_ntt_tables(n)
    w = list(a)
    m = 0
    length = n >> 1
    while length >= 1:
        start = 0
        while start < n:
            m += 1
            z = zetas[m]
            for j in range(start, start + length):
                t = (z * w[j + length]) % Q
                u = w[j]
                w[j + length] = (u - t) % Q
                w[j] = (u + t) % Q
            start += length << 1
        length >>= 1
    return w


def intt(a: List[int]) -> List[int]:
    """Inverse NTT matching FIPS 204 Algorithm 42 (Gentleman-Sande, including n^-1)."""
    n = len(a)
    zetas, inv_n = _get_ntt_tables(n)
    w = list(a)
    m = n
    length = 1
    while length < n:
        start = 0
        while start < n:
            m -= 1
            z = (Q - zetas[m]) % Q
            for j in range(start, start + length):
                t = w[j]
                u = w[j + length]
                w[j] = (t + u) % Q
                w[j + length] = (((t - u) % Q) * z) % Q
            start += length << 1
        length <<= 1
    return [(x * inv_n) % Q for x in w]


def ntt_pointwise(a_hat: List[int], b_hat: List[int]) -> List[int]:
    return [(x * y) % Q for x, y in zip(a_hat, b_hat)]


def ntt_mul(a: List[int], b: List[int]) -> List[int]:
    return intt(ntt_pointwise(ntt(a), ntt(b)))


def poly_add(a: List[int], b: List[int]) -> List[int]:
    return [(x + y) % Q for x, y in zip(a, b)]


def poly_sub(a: List[int], b: List[int]) -> List[int]:
    return [(x - y) % Q for x, y in zip(a, b)]


def poly_add_int(a: List[int], b: List[int]) -> List[int]:
    return [x + y for x, y in zip(a, b)]


def sparse_poly_mul_modq(c: List[int], f: List[int]) -> List[int]:
    """Exact negacyclic multiplication c * f mod (X^n + 1, Q) exploiting sparse c in {-1,0,1}^n."""
    n = len(c)
    res = [0] * n
    for i, ci in enumerate(c):
        if ci == 0:
            continue
        if ci == 1:
            for j in range(n - i):
                res[i + j] += f[j]
            for j in range(n - i, n):
                res[i + j - n] -= f[j]
        elif ci == -1:
            for j in range(n - i):
                res[i + j] -= f[j]
            for j in range(n - i, n):
                res[i + j - n] += f[j]
        else:
            for j in range(n - i):
                res[i + j] += ci * f[j]
            for j in range(n - i, n):
                res[i + j - n] -= ci * f[j]
    return [x % Q for x in res]


def sparse_poly_mul_int(c: List[int], f: List[int]) -> List[int]:
    """Exact negacyclic multiplication c * f in Z[X]/(X^n + 1) with NO modular reduction."""
    n = len(c)
    res = [0] * n
    for i, ci in enumerate(c):
        if ci == 0:
            continue
        if ci == 1:
            for j in range(n - i):
                res[i + j] += f[j]
            for j in range(n - i, n):
                res[i + j - n] -= f[j]
        elif ci == -1:
            for j in range(n - i):
                res[i + j] -= f[j]
            for j in range(n - i, n):
                res[i + j - n] += f[j]
        else:
            for j in range(n - i):
                res[i + j] += ci * f[j]
            for j in range(n - i, n):
                res[i + j - n] -= ci * f[j]
    return res


def poly_mul_schoolbook(a: List[int], b: List[int]) -> List[int]:
    n = len(a)
    res = [0] * n
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            if i + j < n:
                res[i + j] += ai * bj
            else:
                res[i + j - n] -= ai * bj
    return [x % Q for x in res]


# ---------------------------------------------------------------------------
# FIPS 204 Rounding, Decomposition & Hints (Algorithms 35-40)
# ---------------------------------------------------------------------------

def mod_pm(r: int, alpha: int) -> int:
    """Centered remainder r mod^{+-} alpha in (-alpha/2, alpha/2]."""
    x = r % alpha
    if x > (alpha >> 1):
        x -= alpha
    return x


def power2round(r: int, d: int = 13) -> Tuple[int, int]:
    """FIPS 204 Algorithm 35: r = r1 * 2^d + r0 mod Q with r0 in (-2^{d-1}, 2^{d-1}]."""
    rp = r % Q
    r0 = mod_pm(rp, 1 << d)
    r1 = (rp - r0) >> d
    return r1, r0


def decompose(r: int, gamma2: int, q: int = Q) -> Tuple[int, int]:
    """FIPS 204 Algorithm 36: Decompose(r) -> (r1, r0)."""
    rp = r % q
    two_g2 = gamma2 << 1
    r0 = mod_pm(rp, two_g2)
    if rp - r0 == q - 1:
        r1 = 0
        r0 -= 1
    else:
        r1 = (rp - r0) // two_g2
    return r1, r0


def high_bits(r: int, gamma2: int, q: int = Q) -> int:
    return decompose(r, gamma2, q)[0]


def low_bits(r: int, gamma2: int, q: int = Q) -> int:
    return decompose(r, gamma2, q)[1]


def make_hint(z: int, r: int, gamma2: int, q: int = Q) -> int:
    """FIPS 204 Algorithm 39."""
    r1 = high_bits(r, gamma2, q)
    v1 = high_bits(r + z, gamma2, q)
    return 1 if r1 != v1 else 0


def use_hint(h: int, r: int, gamma2: int, q: int = Q) -> int:
    """FIPS 204 Algorithm 40."""
    m = (q - 1) // (gamma2 << 1)
    r1, r0 = decompose(r, gamma2, q)
    if h == 1:
        if r0 > 0:
            return (r1 + 1) % m
        return (r1 - 1) % m
    return r1


def poly_power2round(poly: List[int], d: int) -> Tuple[List[int], List[int]]:
    r1, r0 = [], []
    for c in poly:
        a, b = power2round(c, d)
        r1.append(a)
        r0.append(b)
    return r1, r0


def poly_high_bits(poly: List[int], gamma2: int) -> List[int]:
    return [high_bits(c, gamma2) for c in poly]


def poly_low_bits(poly: List[int], gamma2: int) -> List[int]:
    return [low_bits(c, gamma2) for c in poly]


def inf_norm_vec(vec: List[List[int]], modulus: Optional[int] = None) -> int:
    m = 0
    for poly in vec:
        for c in poly:
            v = abs(mod_pm(c, modulus)) if modulus is not None else abs(c)
            if v > m:
                m = v
    return m


# ---------------------------------------------------------------------------
# Canonical Hint Packing & Unpacking (FIPS 204 Algorithms 20-21)
# ---------------------------------------------------------------------------

def pack_hints(h_vec: List[List[int]], omega: int, k: int) -> bytes:
    """FIPS 204 Algorithm 20: HintBitPack -> length (omega + k) bytes."""
    y = bytearray(omega + k)
    index = 0
    for i in range(k):
        for j, bit in enumerate(h_vec[i]):
            if bit != 0:
                if index >= omega:
                    raise ValueError("Hint weight exceeds omega")
                y[index] = j
                index += 1
        y[omega + i] = index
    return bytes(y)


def unpack_hints_strict(y: bytes, omega: int, k: int, n: int) -> Optional[List[List[int]]]:
    """FIPS 204 Algorithm 21: strict canonical HintBitUnpack (rejects unsorted, duplicates, nonzero padding)."""
    if len(y) != omega + k:
        return None
    h = [[0] * n for _ in range(k)]
    index = 0
    for i in range(k):
        limit = y[omega + i]
        if limit < index or limit > omega:
            return None
        first = index
        while index < limit:
            pos = y[index]
            if pos >= n:
                return None
            if index > first and y[index - 1] >= pos:
                # Non-increasing or duplicate index -> SUF-CMA malleability violation
                return None
            h[i][pos] = 1
            index += 1
    # Check remaining padding bytes are strictly zero
    for j in range(index, omega):
        if y[j] != 0:
            return None
    return h


def unpack_hints_permissive(y: bytes, omega: int, k: int, n: int) -> Optional[List[List[int]]]:
    """
    Intentionally flawed permissive hint decoder (for Script 4 negative conformance testing ONLY).
    Omits strict monotonicity within a polynomial and ignores non-zero trailing padding.
    """
    if len(y) != omega + k:
        return None
    h = [[0] * n for _ in range(k)]
    index = 0
    for i in range(k):
        limit = y[omega + i]
        if limit < index or limit > omega:
            return None
        while index < limit:
            pos = y[index]
            if pos >= n:
                return None
            h[i][pos] = 1
            index += 1
    return h


# ---------------------------------------------------------------------------
# SHAKE-256 Sampling Primitives
# ---------------------------------------------------------------------------

def _xof_stream(prefix: bytes, outlen: int) -> bytes:
    return hashlib.shake_256(prefix).digest(outlen)


def _poly_uniform_from_xof(seed: bytes, i: int, j: int, n: int) -> List[int]:
    """Rejection sampling in [0, Q) from 3-byte chunks (FIPS 204 RejNTTPoly)."""
    xof_in = seed + bytes([j, i])
    # Expected ~3.01 bytes per coefficient; over-request to finish in 1 call normally
    need = n * 4 + 64
    out = []
    block_off = 0
    stream = _xof_stream(xof_in, need)
    pos = 0
    while len(out) < n:
        if pos + 3 > len(stream):
            block_off += 1
            stream = _xof_stream(xof_in + block_off.to_bytes(2, "little"), need)
            pos = 0
        b0, b1, b2 = stream[pos], stream[pos + 1], stream[pos + 2] & 0x7F
        pos += 3
        val = b0 | (b1 << 8) | (b2 << 16)
        if val < Q:
            out.append(val)
    return out


def expand_a(rho: bytes, params: MLDSAParams) -> List[List[List[int]]]:
    """Returns k x l matrix A_hat in NTT domain."""
    return [
        [_poly_uniform_from_xof(rho, i, j, params.n) for j in range(params.l)]
        for i in range(params.k)
    ]


def _poly_uniform_eta(rho_prime: bytes, idx: int, eta: int, n: int) -> List[int]:
    """Sample small polynomial in [-eta, eta] using SHAKE-256."""
    xof_in = rho_prime + idx.to_bytes(2, "little")
    stream = _xof_stream(xof_in, n * 2 + 64)
    out = []
    pos = 0
    extra = 0
    while len(out) < n:
        if pos >= len(stream):
            extra += 1
            stream = _xof_stream(xof_in + extra.to_bytes(2, "little"), n * 2 + 64)
            pos = 0
        b = stream[pos]
        pos += 1
        t0 = b & 0x0F
        t1 = b >> 4
        if eta == 2:
            if t0 < 15:
                out.append(2 - (t0 % 5))
            if t1 < 15 and len(out) < n:
                out.append(2 - (t1 % 5))
        elif eta == 4:
            if t0 < 9:
                out.append(4 - t0)
            if t1 < 9 and len(out) < n:
                out.append(4 - t1)
        else:
            raise ValueError(f"Unsupported eta={eta}")
    return out


def expand_mask(rho_pp: bytes, kappa: int, params: MLDSAParams) -> List[List[int]]:
    """Sample mask vector y in [-gamma1 + 1, gamma1]^l using SHAKE-256 (FIPS 204 ExpandMask)."""
    #gamma1 is 2^17 (18 bits -> 9 bytes per 4 coeffs) or 2^19 (20 bits -> 5 bytes per 2 coeffs)
    bits = params.gamma1.bit_length()  # 18 for gamma1=2^17, 20 for gamma1=2^19
    nbytes_per_poly = (params.n * bits) // 8
    y_vec = []
    mask = (1 << bits) - 1
    for r in range(params.l):
        buf = _xof_stream(rho_pp + (kappa + r).to_bytes(2, "little"), nbytes_per_poly)
        bit_int = int.from_bytes(buf, "little")
        poly = []
        for idx in range(params.n):
            val = (bit_int >> (idx * bits)) & mask
            poly.append(params.gamma1 - val)
        y_vec.append(poly)
    return y_vec


def sample_in_ball(c_tilde: bytes, tau: int, n: int) -> List[int]:
    """FIPS 204 Algorithm 29: SampleInBall -> c in {-1, 0, +1}^n with weight tau."""
    stream = _xof_stream(c_tilde, 8 + n * 3)
    signs = int.from_bytes(stream[:8], "little")
    c = [0] * n
    pos = 8
    extra = 0
    sign_bit = 0
    for i in range(n - tau, n):
        while True:
            if pos >= len(stream):
                extra += 1
                stream = _xof_stream(c_tilde + extra.to_bytes(2, "little"), n * 2)
                pos = 0
            j = stream[pos]
            pos += 1
            if n < 256:
                j %= (i + 1)
                break
            if j <= i:
                break
        c[i] = c[j]
        c[j] = -1 if ((signs >> sign_bit) & 1) else 1
        sign_bit += 1
    return c


def _hash_w1(w1: List[List[int]], m_buckets: int) -> bytes:
    """Compact deterministic encoding of w1 for challenge hash H(mu || w1Encode(w1))."""
    if m_buckets <= 16:
        # 4 bits per coeff
        out = bytearray()
        for poly in w1:
            for i in range(0, len(poly), 2):
                out.append((poly[i] & 0x0F) | ((poly[i + 1] & 0x0F) << 4))
        return bytes(out)
    # m_buckets = 44 (6 bits) or larger (up to 16 bits for toy)
    bits = max(6, (m_buckets - 1).bit_length())
    nbytes = (bits + 7) // 8
    out = bytearray()
    for poly in w1:
        for val in poly:
            out.extend(int(val).to_bytes(nbytes, "little"))
    return bytes(out)


# ---------------------------------------------------------------------------
# KeyGen, Sign, Verify
# ---------------------------------------------------------------------------

def keygen(params: MLDSAParams, seed: Optional[bytes] = None) -> Tuple[dict, dict]:
    if seed is None:
        seed = os.urandom(32)
    h = hashlib.shake_256(seed + bytes([params.k, params.l])).digest(128)
    rho, rho_prime, key_k = h[:32], h[32:96], h[96:128]

    A_hat = expand_a(rho, params)
    s1 = [_poly_uniform_eta(rho_prime, r, params.eta, params.n) for r in range(params.l)]
    s2 = [
        _poly_uniform_eta(rho_prime, params.l + r, params.eta, params.n)
        for r in range(params.k)
    ]

    s1_hat = [ntt([x % Q for x in p]) for p in s1]
    t = []
    for i in range(params.k):
        acc_hat = [0] * params.n
        for j in range(params.l):
            prod = ntt_pointwise(A_hat[i][j], s1_hat[j])
            acc_hat = [(a + b) % Q for a, b in zip(acc_hat, prod)]
        t_i = poly_add(intt(acc_hat), s2[i])
        t.append(t_i)

    t1, t0 = [], []
    for t_i in t:
        r1, r0 = poly_power2round(t_i, params.d)
        t1.append(r1)
        t0.append(r0)

    t1_bytes = b"".join(x.to_bytes(2, "little") for poly in t1 for x in poly)
    tr = hashlib.shake_256(rho + t1_bytes).digest(64)

    pk = {"params_name": params.name, "rho": rho, "t1": t1, "A_hat": A_hat, "tr": tr}
    sk = {
        "params_name": params.name,
        "rho": rho,
        "K": key_k,
        "tr": tr,
        "s1": s1,
        "s2": s2,
        "t0": t0,
        "t": t,
        "t1": t1,
        "A_hat": A_hat,
        "s1_hat": s1_hat,
        "s2_hat": [ntt([x % Q for x in p]) for p in s2],
        "t0_hat": [ntt([x % Q for x in p]) for p in t0],
    }
    return pk, sk


def sign(
    sk: dict,
    msg: bytes,
    params: Optional[MLDSAParams] = None,
    rnd: Optional[bytes] = None,
    deterministic: bool = False,
    disable_z_reject: bool = False,
    max_attempts: int = 200,
) -> Tuple[dict, dict]:
    """
    FIPS 204 ML-DSA signing with detailed rejection statistics.
    `disable_z_reject` MUST remain False in normal use; enabled only in Script 4's audit.
    """
    if params is None:
        params = PARAMS[sk["params_name"]]
    if rnd is None:
        rnd = bytes(32) if deterministic else os.urandom(32)

    mu = hashlib.shake_256(sk["tr"] + msg).digest(64)
    rho_pp = hashlib.shake_256(sk["K"] + rnd + mu).digest(64)

    A_hat = sk["A_hat"]
    s1 = sk["s1"]
    s2 = sk["s2"]
    t0 = sk["t0"]

    kappa = 0
    stats = {
        "attempts": 0,
        "rej_z": 0,
        "rej_r0": 0,
        "rej_ct0": 0,
        "rej_wt": 0,
    }

    for _ in range(max_attempts):
        stats["attempts"] += 1
        y = expand_mask(rho_pp, kappa, params)
        kappa += params.l

        y_hat = [ntt([val % Q for val in p]) for p in y]
        w = []
        for i in range(params.k):
            acc_hat = [0] * params.n
            for j in range(params.l):
                prod = ntt_pointwise(A_hat[i][j], y_hat[j])
                acc_hat = [(a + b) % Q for a, b in zip(acc_hat, prod)]
            w.append(intt(acc_hat))

        w1 = [poly_high_bits(w_i, params.gamma2) for w_i in w]
        w1_enc = _hash_w1(w1, params.m_buckets)
        c_tilde = hashlib.shake_256(mu + w1_enc).digest(params.c_tilde_bytes)
        c = sample_in_ball(c_tilde, params.tau, params.n)

        # Compute c*s1, c*s2, c*t0 directly over Z using sparse negacyclic mul
        cs1 = [sparse_poly_mul_int(c, p) for p in s1]
        z = [poly_add_int(y[j], cs1[j]) for j in range(params.l)]

        if not disable_z_reject:
            if inf_norm_vec(z) >= params.gamma1 - params.beta:
                stats["rej_z"] += 1
                continue

        cs2 = [sparse_poly_mul_int(c, p) for p in s2]
        w_minus_cs2 = [[(w[i][idx] - cs2[i][idx]) % Q for idx in range(params.n)] for i in range(params.k)]
        r0 = [poly_low_bits(w_minus_cs2[i], params.gamma2) for i in range(params.k)]

        if inf_norm_vec(r0) >= params.gamma2 - params.beta:
            stats["rej_r0"] += 1
            continue

        ct0 = [sparse_poly_mul_int(c, p) for p in t0]
        if inf_norm_vec(ct0) >= params.gamma2:
            stats["rej_ct0"] += 1
            continue

        h_vec = [
            [
                make_hint((-ct0[i][idx]) % Q, (w_minus_cs2[i][idx] + ct0[i][idx]) % Q, params.gamma2)
                for idx in range(params.n)
            ]
            for i in range(params.k)
        ]
        wt_h = sum(sum(poly) for poly in h_vec)
        if wt_h > params.omega:
            stats["rej_wt"] += 1
            continue

        h_packed = pack_hints(h_vec, params.omega, params.k)
        sig = {
            "c_tilde": c_tilde,
            "z": z,
            "h": h_vec,
            "h_packed": h_packed,
            "wt_h": wt_h,
        }
        return sig, stats

    raise RuntimeError(f"Signing exceeded max_attempts={max_attempts}")


def compute_verifier_v(pk: dict, msg: bytes, sig: dict, params: Optional[MLDSAParams] = None) -> Tuple[List[List[int]], List[int], bytes]:
    """Compute public verifier intermediate v = A z - c t1 2^d (mod q), challenge c, and mu."""
    if params is None:
        params = PARAMS[pk["params_name"]]
    mu = hashlib.shake_256(pk["tr"] + msg).digest(64)
    c = sample_in_ball(sig["c_tilde"], params.tau, params.n)
    c_hat = ntt([x % Q for x in c])
    z_hat = [ntt([x % Q for x in p]) for p in sig["z"]]
    A_hat = pk["A_hat"]
    t1 = pk["t1"]
    pow2d = 1 << params.d

    v = []
    for i in range(params.k):
        acc_hat = [0] * params.n
        for j in range(params.l):
            prod = ntt_pointwise(A_hat[i][j], z_hat[j])
            acc_hat = [(a + b) % Q for a, b in zip(acc_hat, prod)]
        az_i = intt(acc_hat)
        t1_scaled_hat = ntt([(x * pow2d) % Q for x in t1[i]])
        ct1_i = intt(ntt_pointwise(c_hat, t1_scaled_hat))
        v.append([(az_i[idx] - ct1_i[idx]) % Q for idx in range(params.n)])
    return v, c, mu


def verify(
    pk: dict,
    msg: bytes,
    sig: dict,
    params: Optional[MLDSAParams] = None,
    strict_hints: bool = True,
) -> Tuple[bool, str]:
    """FIPS 204 Algorithm 3 strict verification (returns `(ok, reason)`)."""
    if params is None:
        params = PARAMS[pk["params_name"]]

    z = sig["z"]
    if len(z) != params.l or any(len(p) != params.n for p in z):
        return False, "bad_z_shape"
    if inf_norm_vec(z) >= params.gamma1 - params.beta:
        return False, "z_norm_exceeded"

    if "h_packed" in sig and sig["h_packed"] is not None:
        if strict_hints:
            h_vec = unpack_hints_strict(sig["h_packed"], params.omega, params.k, params.n)
        else:
            h_vec = unpack_hints_permissive(sig["h_packed"], params.omega, params.k, params.n)
        if h_vec is None:
            return False, "noncanonical_or_invalid_hints"
    else:
        h_vec = sig["h"]
        if sum(sum(p) for p in h_vec) > params.omega:
            return False, "hint_weight_exceeded"

    v, _c, mu = compute_verifier_v(pk, msg, sig, params)
    w1_prime = [
        [use_hint(h_vec[i][idx], v[i][idx], params.gamma2) for idx in range(params.n)]
        for i in range(params.k)
    ]
    w1_enc = _hash_w1(w1_prime, params.m_buckets)
    c_tilde_prime = hashlib.shake_256(mu + w1_enc).digest(params.c_tilde_bytes)
    if c_tilde_prime != sig["c_tilde"]:
        return False, "challenge_mismatch"
    return True, "valid"


def unwrapped_t0_observable(v: List[List[int]], h_vec: List[List[int]], params: MLDSAParams) -> List[List[int]]:
    """
    Pure black-box unwrapped observable Y_{i,j} computed solely from public (pk, msg, sig):
      Y_{i,j} = mod_pm(v_{i,j} - UseHint(h_{i,j}, v_{i,j}) * 2*gamma2, q).
    Theorem: For every honest FIPS 204 signature, Y_{i,j} == (c * t0)_{i,j} + r0_{i,j}
    EXACTLY over Z (with zero modular wraparound!).
    """
    two_g2 = params.gamma2 << 1
    out = []
    for i in range(params.k):
        row = []
        vi = v[i]
        hi = h_vec[i]
        for j in range(params.n):
            w1 = use_hint(hi[j], vi[j], params.gamma2)
            row.append(mod_pm(vi[j] - w1 * two_g2, params.q))
        out.append(row)
    return out


# ---------------------------------------------------------------------------
# Self-Test Suite
# ---------------------------------------------------------------------------

def run_self_test() -> dict:
    rng = random.Random(42)
    results = {}

    # 1. NTT vs schoolbook equivalence for n=256 and n=32
    for n in (256, 32):
        for _ in range(25):
            a = [rng.randrange(Q) for _ in range(n)]
            b = [rng.randrange(Q) for _ in range(n)]
            assert ntt_mul(a, b) == poly_mul_schoolbook(a, b), f"NTT mismatch n={n}"
            assert intt(ntt(a)) == a, f"INTT mismatch n={n}"
    results["ntt_exact"] = True

    # 2. Decompose / Power2Round / MakeHint / UseHint edge cases
    for pname in ("ML-DSA-44", "ML-DSA-65", "ML-DSA-87", "ML-DSA-TOY-32"):
        p = PARAMS[pname]
        test_vals = [0, 1, 2, Q - 2, Q - 1, Q - p.gamma2, p.gamma2, 2 * p.gamma2, Q // 2]
        test_vals += [rng.randrange(Q) for _ in range(200)]
        for r in test_vals:
            r1, r0 = power2round(r, p.d)
            assert (r1 * (1 << p.d) + r0) % Q == r % Q
            assert -(1 << (p.d - 1)) < r0 <= (1 << (p.d - 1))

            d1, d0 = decompose(r, p.gamma2, Q)
            assert (d1 * (2 * p.gamma2) + d0) % Q == r % Q
            assert -p.gamma2 <= d0 <= p.gamma2
            assert 0 <= d1 < p.m_buckets

            z = rng.randint(-(p.gamma2 - 1), p.gamma2 - 1)
            h = make_hint(z, r, p.gamma2, Q)
            assert use_hint(h, r, p.gamma2, Q) == high_bits((r + z) % Q, p.gamma2, Q)
    results["rounding_identities_exact"] = True

    # 3. End-to-end KeyGen -> Sign -> Verify + Exact Unwrapped Y == c*t0 + r0 identity
    exact_identity_coords = 0
    exact_identity_mismatches = 0
    avg_attempts = {}
    for pname in ("ML-DSA-44", "ML-DSA-65", "ML-DSA-87", "ML-DSA-TOY-32"):
        p = PARAMS[pname]
        pk, sk = keygen(p, seed=hashlib.sha256(pname.encode()).digest())
        attempts = []
        n_sigs = 15 if p.n == 256 else 30
        for s_idx in range(n_sigs):
            msg = f"test-msg-{pname}-{s_idx}".encode()
            sig, stats = sign(sk, msg, p, rnd=hashlib.sha256(msg).digest())
            attempts.append(stats["attempts"])
            ok, reason = verify(pk, msg, sig, p, strict_hints=True)
            assert ok, f"Verify failed for {pname}: {reason}"

            # Negative check: wrong message must fail
            ok_bad, _ = verify(pk, msg + b"!", sig, p, strict_hints=True)
            assert not ok_bad

            # Verify exact unwrapped observable Y_{i,j} == (c*t0)_{i,j} + r0_{i,j} over Z
            v, c, _ = compute_verifier_v(pk, msg, sig, p)
            Y = unwrapped_t0_observable(v, sig["h"], p)
            ct0 = [sparse_poly_mul_int(c, poly) for poly in sk["t0"]]
            # Reconstruct w - cs2 indirectly? Direct check: Y[i][j] - ct0[i][j] must equal r0[i][j]
            # and satisfy |Y[i][j] - ct0[i][j]| < p.gamma2 - p.beta AND UseHint == high_bits(w - cs2)
            for i in range(p.k):
                for j in range(p.n):
                    exact_identity_coords += 1
                    r0_est = Y[i][j] - ct0[i][j]
                    # Verify mod q consistency and exact integer bound |r0| < gamma2 - beta
                    if abs(r0_est) >= p.gamma2 - p.beta:
                        exact_identity_mismatches += 1
                    # Also verify v - ct0 (mod q) has low_bits == r0_est!
                    w_minus_cs2_ij = (v[i][j] - ct0[i][j]) % Q
                    r0_true = low_bits(w_minus_cs2_ij, p.gamma2, Q)
                    if r0_est != r0_true:
                        exact_identity_mismatches += 1
        avg_attempts[pname] = round(sum(attempts) / len(attempts), 2)

    assert exact_identity_mismatches == 0, f"Unwrapped observable mismatch count={exact_identity_mismatches}"
    results["exact_unwrapped_identity_coords_checked"] = exact_identity_coords
    results["exact_unwrapped_identity_mismatches"] = exact_identity_mismatches
    results["avg_sign_attempts"] = avg_attempts
    return results


if __name__ == "__main__":
    import json
    import time

    t0 = time.perf_counter()
    res = run_self_test()
    res["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    print(json.dumps(res, indent=2))
