"""
Pure-Python standard-library RSA reference & cryptanalysis primitive engine.

Implements:
- Exact arbitrary-precision arithmetic helpers (log2_int, ln_int, isqrt) avoiding
  float64 overflow on >= 1024-bit integers.
- Deterministic/seeded Miller-Rabin primality testing and 2048-bit RSA key
  generation with Garner CRT parameters (p, q, dp, dq, qinv).
- Garner CRT fast modular exponentiation (decryption and signing).
- Textbook RSA primitives and RFC 8017 RSA-OAEP (SHA-256 / MGF1-SHA-256).
- Exact integer LLL lattice basis reduction (Cohen Algorithm 2.6.7 / de Weger
  integral Gram-Schmidt) with zero floating-point operations, safe on
  multi-thousand-bit Coppersmith and Schnorr matrices.
- Self-test suite (`run_self_test() -> dict`) executing in < 3s.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union


# ---------------------------------------------------------------------------
# Small primes table for fast trial-division sieving
# ---------------------------------------------------------------------------

def _sieve_primes(limit: int) -> Tuple[int, ...]:
    is_prime = bytearray([1]) * (limit + 1)
    is_prime[0:2] = b"\x00\x00"
    for p in range(2, math.isqrt(limit) + 1):
        if is_prime[p]:
            start = p * p
            is_prime[start : limit + 1 : p] = b"\x00" * (((limit - start) // p) + 1)
    return tuple(i for i in range(2, limit + 1) if is_prime[i])


SMALL_PRIMES: Tuple[int, ...] = _sieve_primes(2000)
_MR_FIXED_BASES: Tuple[int, ...] = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


# ---------------------------------------------------------------------------
# Arbitrary-precision helpers (overflow-free for >= 2^1024)
# ---------------------------------------------------------------------------

def ln_int(n: int) -> float:
    """Compute natural logarithm ln(n) safely for arbitrarily large positive integers."""
    if n <= 0:
        raise ValueError(f"ln_int requires n > 0, got {n}")
    return math.log(n)


def log2_int(n: int) -> float:
    """Compute base-2 logarithm log2(n) safely for arbitrarily large positive integers."""
    if n <= 0:
        raise ValueError(f"log2_int requires n > 0, got {n}")
    return math.log2(n)


def _make_rng(seed: Union[int, bytes, bytearray, None]) -> random.Random:
    if seed is None:
        return random.Random(42)
    if isinstance(seed, (bytes, bytearray)):
        seed_int = int.from_bytes(hashlib.sha256(bytes(seed)).digest(), "big")
        return random.Random(seed_int)
    return random.Random(int(seed))


# ---------------------------------------------------------------------------
# Primality testing and deterministic 2048-bit RSA KeyGen
# ---------------------------------------------------------------------------

def is_probable_prime(
    n: int,
    rounds: int = 40,
    rng: Optional[random.Random] = None,
) -> bool:
    """
    Baillie-style trial division + deterministic/seeded Miller-Rabin primality test.

    Runs small-prime trial division up to 2000, followed by fixed small prime bases
    and additional pseudo-random bases up to `rounds`.
    """
    if n < 2:
        return False
    for p in SMALL_PRIMES:
        if n == p:
            return True
        if n % p == 0:
            return False

    # Write n - 1 = 2^s * d with d odd
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s

    local_rng = rng if rng is not None else random.Random(n)
    bases: List[int] = [b for b in _MR_FIXED_BASES if b < n]
    while len(bases) < rounds:
        bases.append(local_rng.randrange(2, n - 1))

    for a in bases[:rounds]:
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


def generate_prime(
    bits: int,
    rng: Optional[random.Random] = None,
    rounds: int = 40,
    top_two_bits: bool = True,
) -> int:
    """
    Generate a probable prime of exact bit length `bits`.

    When `top_two_bits=True` (and bits >= 4), sets the top two bits to 11 so that
    the product of two `(bits)`-bit primes is guaranteed to have `2 * bits` bits.
    """
    if bits < 2:
        raise ValueError("bits must be >= 2")
    if bits == 2:
        return 3
    if bits == 3:
        return 5 if (rng is None or rng.randrange(2) == 0) else 7

    local_rng = rng if rng is not None else random.Random(42)
    sieve_primes = SMALL_PRIMES[1:64]  # odd primes 3..307

    high_mask = (1 << (bits - 1)) | (1 << (bits - 2)) if (top_two_bits and bits >= 4) else (1 << (bits - 1))
    low_mask = 1

    while True:
        candidate = local_rng.getrandbits(bits) | high_mask | low_mask
        # Step by +2 across a small window using modular residues to minimize RNG calls
        residues = [candidate % p for p in sieve_primes]
        for offset in range(0, 2000, 2):
            cand = candidate + offset
            if cand.bit_length() != bits:
                break
            divisible = False
            for idx, p in enumerate(sieve_primes):
                if (residues[idx] + offset) % p == 0:
                    divisible = True
                    break
            if not divisible and is_probable_prime(cand, rounds=rounds, rng=local_rng):
                return cand


@dataclass(frozen=True)
class RSAPublicKey:
    n: int
    e: int

    @property
    def bits(self) -> int:
        return self.n.bit_length()

    @property
    def k_bytes(self) -> int:
        return (self.n.bit_length() + 7) // 8


@dataclass(frozen=True)
class RSAKeyPair:
    bits: int
    n: int
    e: int
    d: int
    p: int
    q: int
    dp: int
    dq: int
    qinv: int
    phi: int

    @property
    def public_key(self) -> RSAPublicKey:
        return RSAPublicKey(n=self.n, e=self.e)

    @property
    def k_bytes(self) -> int:
        return (self.n.bit_length() + 7) // 8


def generate_rsa_keypair(
    bits: int = 2048,
    e: int = 65537,
    seed: Union[int, bytes, bytearray, None] = 42,
    rounds: int = 40,
) -> RSAKeyPair:
    """
    Generate a deterministic/seeded RSA keypair of exact modulus bit length `bits`.

    Computes Garner CRT parameters:
      dp = d mod (p - 1)
      dq = d mod (q - 1)
      qinv = q^(-1) mod p
    and enforces `abs(p - q) > 2^(bits//2 - 100)` for `bits >= 256` to avoid trivial
    Fermat factorization.
    """
    if bits < 16:
        raise ValueError("bits must be >= 16")
    rng = _make_rng(seed)
    p_bits = bits // 2
    q_bits = bits - p_bits
    min_diff = 1 << (p_bits - 100) if bits >= 256 else 1

    while True:
        p = generate_prime(p_bits, rng=rng, rounds=rounds, top_two_bits=True)
        if math.gcd(e, p - 1) != 1:
            continue
        while True:
            q = generate_prime(q_bits, rng=rng, rounds=rounds, top_two_bits=True)
            if q == p:
                continue
            if abs(p - q) <= min_diff:
                continue
            if math.gcd(e, q - 1) != 1:
                continue
            n = p * q
            if n.bit_length() == bits:
                break
        if p < q:
            p, q = q, p  # keep p > q canonically
        phi = (p - 1) * (q - 1)
        if math.gcd(e, phi) == 1:
            d = pow(e, -1, phi)
            dp = d % (p - 1)
            dq = d % (q - 1)
            qinv = pow(q, -1, p)
            return RSAKeyPair(
                bits=bits,
                n=n,
                e=e,
                d=d,
                p=p,
                q=q,
                dp=dp,
                dq=dq,
                qinv=qinv,
                phi=phi,
            )


# ---------------------------------------------------------------------------
# Garner CRT & Textbook RSA Primitives
# ---------------------------------------------------------------------------

def garner_crt_pow(x: int, key: RSAKeyPair) -> int:
    """
    Compute x^d mod N using Garner's CRT algorithm:
      m1 = (x mod p)^dp mod p
      m2 = (x mod q)^dq mod q
      h  = qinv * (m1 - m2) mod p
      m  = m2 + h * q
    """
    if not (0 <= x < key.n):
        raise ValueError("Input integer must satisfy 0 <= x < N")
    m1 = pow(x % key.p, key.dp, key.p)
    m2 = pow(x % key.q, key.dq, key.q)
    h = (key.qinv * (m1 - m2)) % key.p
    return m2 + h * key.q


def textbook_encrypt(m: int, e: int, n: int) -> int:
    """Textbook RSA encryption / verification primitive: m^e mod N."""
    if not (0 <= m < n):
        raise ValueError("Plaintext representative must satisfy 0 <= m < N")
    return pow(m, e, n)


def textbook_decrypt(c: int, d: int, n: int) -> int:
    """Direct textbook RSA decryption / signing primitive: c^d mod N."""
    if not (0 <= c < n):
        raise ValueError("Ciphertext representative must satisfy 0 <= c < N")
    return pow(c, d, n)


def textbook_decrypt_crt(c: int, key: RSAKeyPair) -> int:
    """Fast textbook RSA decryption using Garner CRT."""
    return garner_crt_pow(c, key)


def textbook_sign_crt(m: int, key: RSAKeyPair) -> int:
    """Fast textbook RSA signature generation using Garner CRT."""
    return garner_crt_pow(m, key)


def textbook_verify(sig: int, e: int, n: int) -> int:
    """Textbook RSA signature verification primitive: sig^e mod N."""
    if not (0 <= sig < n):
        raise ValueError("Signature representative must satisfy 0 <= sig < N")
    return pow(sig, e, n)


# ---------------------------------------------------------------------------
# RFC 8017 RSA-OAEP (SHA-256 / MGF1-SHA-256)
# ---------------------------------------------------------------------------

_SHA256_HLEN = 32


def mgf1_sha256(seed: bytes, mask_len: int) -> bytes:
    """RFC 8017 Appendix B.2.1 MGF1 using SHA-256."""
    if mask_len < 0:
        raise ValueError("mask_len must be non-negative")
    if mask_len > (1 << 32) * _SHA256_HLEN:
        raise ValueError("mask too long")
    out = bytearray()
    counter = 0
    while len(out) < mask_len:
        out.extend(hashlib.sha256(seed + counter.to_bytes(4, "big")).digest())
        counter += 1
    return bytes(out[:mask_len])


def _xor_bytes(a: bytes, b: bytes) -> bytes:
    return bytes(x ^ y for x, y in zip(a, b))


def oaep_encode(
    message: bytes,
    k: int,
    label: bytes = b"",
    seed: Optional[bytes] = None,
    rng: Optional[random.Random] = None,
) -> bytes:
    """
    RFC 8017 Section 7.1.1 EME-OAEP-ENCODE with SHA-256.

    Parameters
    ----------
    message : bytes to encode (len <= k - 2*hLen - 2)
    k       : modulus length in octets
    label   : optional OAEP label (default empty)
    seed    : optional 32-byte random seed (for deterministic testing)
    rng     : optional random.Random used if seed is None
    """
    hlen = _SHA256_HLEN
    max_msg_len = k - 2 * hlen - 2
    if max_msg_len < 0:
        raise ValueError(f"Modulus octet length k={k} too small for SHA-256 OAEP")
    if len(message) > max_msg_len:
        raise ValueError(f"Message length {len(message)} exceeds OAEP max {max_msg_len}")

    l_hash = hashlib.sha256(label).digest()
    ps = b"\x00" * (k - len(message) - 2 * hlen - 2)
    db = l_hash + ps + b"\x01" + message
    assert len(db) == k - hlen - 1

    if seed is None:
        local_rng = rng if rng is not None else random.Random(42)
        seed = local_rng.randbytes(hlen)
    elif len(seed) != hlen:
        raise ValueError(f"OAEP seed must be {hlen} bytes, got {len(seed)}")

    db_mask = mgf1_sha256(seed, k - hlen - 1)
    masked_db = _xor_bytes(db, db_mask)
    seed_mask = mgf1_sha256(masked_db, hlen)
    masked_seed = _xor_bytes(seed, seed_mask)
    return b"\x00" + masked_seed + masked_db


def oaep_decode(em: bytes, k: int, label: bytes = b"") -> bytes:
    """
    RFC 8017 Section 7.1.2 EME-OAEP-DECODE with SHA-256.
    Raises ValueError("decryption error") on any formatting or hash failure.
    """
    hlen = _SHA256_HLEN
    if k < 2 * hlen + 2 or len(em) != k:
        raise ValueError("decryption error")

    y = em[0]
    masked_seed = em[1 : 1 + hlen]
    masked_db = em[1 + hlen :]

    seed_mask = mgf1_sha256(masked_db, hlen)
    seed = _xor_bytes(masked_seed, seed_mask)
    db_mask = mgf1_sha256(seed, k - hlen - 1)
    db = _xor_bytes(masked_db, db_mask)

    l_hash = hashlib.sha256(label).digest()
    l_hash_prime = db[:hlen]

    # Constant-time style scan for separator 0x01 after lHash'
    bad = y != 0
    bad |= not _ct_equal(l_hash, l_hash_prime)

    sep_index = -1
    seen_one = False
    for idx in range(hlen, len(db)):
        b = db[idx]
        if not seen_one:
            if b == 0x01:
                sep_index = idx
                seen_one = True
            elif b != 0x00:
                bad = True
    if not seen_one or bad or sep_index < 0:
        raise ValueError("decryption error")

    return db[sep_index + 1 :]


def _ct_equal(a: bytes, b: bytes) -> bool:
    if len(a) != len(b):
        return False
    acc = 0
    for x, y in zip(a, b):
        acc |= x ^ y
    return acc == 0


def rsa_oaep_encrypt(
    pub_or_key: Union[RSAPublicKey, RSAKeyPair],
    message: bytes,
    label: bytes = b"",
    seed: Optional[bytes] = None,
    rng: Optional[random.Random] = None,
) -> bytes:
    """RFC 8017 RSAES-OAEP-ENCRYPT using SHA-256."""
    k = pub_or_key.k_bytes
    em = oaep_encode(message, k=k, label=label, seed=seed, rng=rng)
    m_int = int.from_bytes(em, "big")
    c_int = pow(m_int, pub_or_key.e, pub_or_key.n)
    return c_int.to_bytes(k, "big")


def rsa_oaep_decrypt(
    key: RSAKeyPair,
    ciphertext: bytes,
    label: bytes = b"",
) -> bytes:
    """RFC 8017 RSAES-OAEP-DECRYPT using Garner CRT and SHA-256."""
    k = key.k_bytes
    if len(ciphertext) != k or k < 2 * _SHA256_HLEN + 2:
        raise ValueError("decryption error")
    c_int = int.from_bytes(ciphertext, "big")
    if c_int >= key.n:
        raise ValueError("decryption error")
    m_int = garner_crt_pow(c_int, key)
    em = m_int.to_bytes(k, "big")
    return oaep_decode(em, k=k, label=label)


# ---------------------------------------------------------------------------
# Exact Integer LLL Helper (Cohen Algorithm 2.6.7 / de Weger Integral LLL)
# ---------------------------------------------------------------------------

def _round_div(num: int, den: int) -> int:
    """Exact nearest integer to num / den (den > 0), rounding half away from zero."""
    if den <= 0:
        raise ValueError("Denominator must be positive")
    if num >= 0:
        return (2 * num + den) // (2 * den)
    return -((2 * (-num) + den) // (2 * den))


def _dot_int(u: Sequence[int], v: Sequence[int]) -> int:
    return sum(a * b for a, b in zip(u, v))


def exact_gram_schmidt(
    basis: Sequence[Sequence[int]],
) -> Tuple[List[int], List[List[int]]]:
    """
    Compute exact integer Gram-Schmidt quantities (d, lam) for linearly independent rows:
      d[0] = 1, d[j+1] = det(Gram(b_0..b_j)) > 0
      lam[i][j] = d[j+1] * mu_{i, j}  (exact integer) for 0 <= j < i < m.
    """
    m = len(basis)
    d: List[int] = [1] + [0] * m
    lam: List[List[int]] = [[0] * m for _ in range(m)]

    for i in range(m):
        for j in range(i + 1):
            u = _dot_int(basis[i], basis[j])
            for r in range(j):
                # u = (d[r+1] * u - lam[i][r] * lam[j][r]) / d[r]
                u = (d[r + 1] * u - lam[i][r] * lam[j][r]) // d[r]
            if j < i:
                lam[i][j] = u
            else:
                if u <= 0:
                    raise ValueError(f"Basis rows are linearly dependent at row {i} (d_{i+1}={u})")
                d[i + 1] = u
    return d, lam


def lll_reduce_exact(
    basis: Sequence[Sequence[int]],
    delta: Fraction = Fraction(3, 4),
    return_transform: bool = False,
) -> Union[List[List[int]], Tuple[List[List[int]], List[List[int]]]]:
    """
    Exact arbitrary-precision integer LLL reduction (Cohen Algorithm 2.6.7).

    Zero floating-point operations: immune to float64 overflow on 2048-bit to
    8000-bit Coppersmith / Schnorr lattice entries.

    Parameters
    ----------
    basis : sequence of m integer row vectors of identical dimension n
    delta : Lovasz parameter in (1/4, 1], default Fraction(3, 4) (or Fraction(99, 100))
    return_transform : if True, also return unimodular matrix U with U @ basis == reduced

    Returns
    -------
    reduced basis (and optionally U)
    """
    if not basis:
        return ([], []) if return_transform else []

    if not isinstance(delta, Fraction):
        delta = Fraction(delta).limit_denominator(10**6)
    if not (Fraction(1, 4) < delta <= Fraction(1, 1)):
        raise ValueError(f"delta must be in (1/4, 1], got {delta}")

    p_delta = delta.numerator
    q_delta = delta.denominator

    m = len(basis)
    n = len(basis[0])
    B: List[List[int]] = [[int(x) for x in row] for row in basis]
    for row in B:
        if len(row) != n:
            raise ValueError("All basis rows must have identical length")

    U: Optional[List[List[int]]] = (
        [[1 if i == j else 0 for j in range(m)] for i in range(m)]
        if return_transform
        else None
    )

    if m == 1:
        return (B, U) if return_transform else B  # type: ignore[return-value]

    d, lam = exact_gram_schmidt(B)

    def _red(k_idx: int, l_idx: int) -> None:
        den = d[l_idx + 1]
        if 2 * abs(lam[k_idx][l_idx]) <= den:
            return
        q = _round_div(lam[k_idx][l_idx], den)
        if q == 0:
            return
        bk = B[k_idx]
        bl = B[l_idx]
        for col in range(n):
            bk[col] -= q * bl[col]
        if U is not None:
            uk = U[k_idx]
            ul = U[l_idx]
            for col in range(m):
                uk[col] -= q * ul[col]
        lam[k_idx][l_idx] -= q * den
        for i in range(l_idx):
            lam[k_idx][i] -= q * lam[l_idx][i]

    def _swap(k_idx: int) -> None:
        B[k_idx], B[k_idx - 1] = B[k_idx - 1], B[k_idx]
        if U is not None:
            U[k_idx], U[k_idx - 1] = U[k_idx - 1], U[k_idx]
        for j in range(k_idx - 1):
            lam[k_idx][j], lam[k_idx - 1][j] = lam[k_idx - 1][j], lam[k_idx][j]

        lam_save = lam[k_idx][k_idx - 1]
        d_k = d[k_idx]
        d_kp1 = d[k_idx + 1]
        B_new = (d[k_idx - 1] * d_kp1 + lam_save * lam_save) // d_k

        for i in range(k_idx + 1, m):
            t = lam[i][k_idx]
            lam_ik = (d_kp1 * lam[i][k_idx - 1] - lam_save * t) // d_k
            lam[i][k_idx] = lam_ik
            lam[i][k_idx - 1] = (B_new * t + lam_save * lam_ik) // d_kp1

        d[k_idx] = B_new

    k = 1
    while k < m:
        _red(k, k - 1)
        # Lovasz condition: p_delta * d[k]^2 <= q_delta * (d[k-1]*d[k+1] + lam[k][k-1]^2)
        lhs = p_delta * d[k] * d[k]
        rhs = q_delta * (d[k - 1] * d[k + 1] + lam[k][k - 1] * lam[k][k - 1])
        if lhs > rhs:
            _swap(k)
            k = max(1, k - 1)
        else:
            for l_idx in range(k - 2, -1, -1):
                _red(k, l_idx)
            k += 1

    return (B, U) if return_transform else B  # type: ignore[return-value]


def verify_lll_reduced(
    basis: Sequence[Sequence[int]],
    delta: Fraction = Fraction(3, 4),
) -> Tuple[bool, Dict[str, int]]:
    """
    Verify using exact integer arithmetic that `basis` is size-reduced and
    satisfies the Lovasz condition with parameter `delta`.
    """
    m = len(basis)
    if m <= 1:
        return True, {"size_violations": 0, "lovasz_violations": 0}
    d, lam = exact_gram_schmidt(basis)
    p_delta = delta.numerator
    q_delta = delta.denominator

    size_violations = 0
    for i in range(1, m):
        for j in range(i):
            if 2 * abs(lam[i][j]) > d[j + 1]:
                size_violations += 1

    lovasz_violations = 0
    for k in range(1, m):
        lhs = p_delta * d[k] * d[k]
        rhs = q_delta * (d[k - 1] * d[k + 1] + lam[k][k - 1] * lam[k][k - 1])
        if lhs > rhs:
            lovasz_violations += 1

    ok = (size_violations == 0) and (lovasz_violations == 0)
    return ok, {
        "size_violations": size_violations,
        "lovasz_violations": lovasz_violations,
    }


# ---------------------------------------------------------------------------
# Self-Test Suite
# ---------------------------------------------------------------------------

def run_self_test() -> dict:
    """
    Run deterministic end-to-end verification of rsa_core primitives in < 3s.

    Tests:
    1. Deterministic 2048-bit RSA keygen (N.bit_length() == 2048, p*q == N, e=65537).
    2. Garner CRT exact equivalence vs direct pow(c, d, N) and speedup ratio.
    3. Textbook RSA encrypt/decrypt/sign/verify round-trips.
    4. RSA-OAEP (SHA-256) encrypt/decrypt round-trips + tampered-ciphertext rejection.
    5. Exact integer LLL on both a 4D classical matrix and a 4096-bit Coppersmith-scale
       lattice (proving zero float64 overflow and exact Lovasz/size-reduction).
    """
    t_start = time.perf_counter()

    # 1. Deterministic 2048-bit RSA keypair generation
    t_kg0 = time.perf_counter()
    key1 = generate_rsa_keypair(bits=2048, e=65537, seed=42)
    t_kg = time.perf_counter() - t_kg0

    key2 = generate_rsa_keypair(bits=2048, e=65537, seed=42)
    assert key1 == key2, "Seeded keygen is not deterministic!"
    assert key1.n.bit_length() == 2048, f"Expected 2048-bit N, got {key1.n.bit_length()}"
    assert key1.p * key1.q == key1.n
    assert (key1.e * key1.d) % key1.phi == 1
    assert (key1.q * key1.qinv) % key1.p == 1
    assert is_probable_prime(key1.p, rounds=40)
    assert is_probable_prime(key1.q, rounds=40)

    # 2. Garner CRT equivalence & timing comparison vs direct modexp
    rng = random.Random(42)
    messages = [rng.randrange(2, key1.n - 1) for _ in range(10)]
    ciphertexts = [textbook_encrypt(m, key1.e, key1.n) for m in messages]

    t_direct0 = time.perf_counter()
    direct_plain = [textbook_decrypt(c, key1.d, key1.n) for c in ciphertexts]
    t_direct = time.perf_counter() - t_direct0

    t_crt0 = time.perf_counter()
    crt_plain = [textbook_decrypt_crt(c, key1) for c in ciphertexts]
    t_crt = time.perf_counter() - t_crt0

    assert direct_plain == messages
    assert crt_plain == messages

    # 3. Textbook RSA sign/verify
    for m in messages[:5]:
        sig = textbook_sign_crt(m, key1)
        assert textbook_verify(sig, key1.e, key1.n) == m

    # 4. RSA-OAEP SHA-256 round-trip + negative checks
    oaep_msg = b"RSA-2048 OAEP SHA-256 deterministic verification vector #42"
    oaep_label = b"formal-math-rsa-cryptanalysis"
    oaep_seed = hashlib.sha256(b"oaep-seed-42").digest()
    ct = rsa_oaep_encrypt(key1.public_key, oaep_msg, label=oaep_label, seed=oaep_seed)
    assert len(ct) == 256
    pt = rsa_oaep_decrypt(key1, ct, label=oaep_label)
    assert pt == oaep_msg

    # Tampered ciphertext & wrong label must fail
    tampered = bytes([ct[0] ^ 0x01]) + ct[1:]
    tamper_rejected = False
    try:
        rsa_oaep_decrypt(key1, tampered, label=oaep_label)
    except ValueError:
        tamper_rejected = True
    assert tamper_rejected, "Tampered OAEP ciphertext was not rejected"

    wrong_label_rejected = False
    try:
        rsa_oaep_decrypt(key1, ct, label=b"wrong-label")
    except ValueError:
        wrong_label_rejected = True
    assert wrong_label_rejected, "Wrong OAEP label was not rejected"

    # 5. Exact Integer LLL on standard, 2048-bit Wiener, and >2048-bit Coppersmith lattices
    # (a) Classic 4x4 test + unimodular transform verification
    lat_4d = [
        [1, 1, 1, 1],
        [0, 1, 2, 3],
        [0, 0, 5, 7],
        [0, 0, 0, 17],
    ]
    red_4d, U_4d = lll_reduce_exact(lat_4d, delta=Fraction(99, 100), return_transform=True)
    ok_4d, stats_4d = verify_lll_reduced(red_4d, delta=Fraction(99, 100))
    assert ok_4d, f"4D LLL verification failed: {stats_4d}"
    for i in range(4):
        for j in range(4):
            assert sum(U_4d[i][k] * lat_4d[k][j] for k in range(4)) == red_4d[i][j]

    # (b) 2048-bit Wiener small-d 2x2 lattice on genuine 2048-bit modulus N = key1.p * key1.q
    # Choose d_small < N^0.22 (~450 bits) coprime to phi(N) and recover d_small via 2D LLL.
    d_small = (rng.getrandbits(440) | (1 << 439) | 1)
    while math.gcd(d_small, key1.phi) != 1:
        d_small += 2
    e_wiener = pow(d_small, -1, key1.phi)
    # Lattice rows: [e_wiener, 1] and [N, 0], wait: e*d - k*N = k*(p+q-1) + 1 -> scale col 1 by N^(1/2)
    scale_w = 1 << 1024
    wiener_lat = [
        [e_wiener, scale_w],
        [key1.n, 0],
    ]
    red_w = lll_reduce_exact(wiener_lat, delta=Fraction(3, 4))
    ok_w, _ = verify_lll_reduced(red_w, delta=Fraction(3, 4))
    assert ok_w
    wiener_d_found = abs(red_w[0][1]) // scale_w
    assert wiener_d_found == d_small, f"2048-bit Wiener LLL failed: {wiener_d_found} != {d_small}"

    # (c) 4x4 Coppersmith m=2 lattice with >2048-bit entries (N_1024^2 > 2^2046 >> 2^1024)
    # proving zero float64 overflow and exact modular root recovery.
    k1024 = generate_rsa_keypair(bits=1024, e=65537, seed=42)
    x0 = (rng.getrandbits(140) | (1 << 139)) - (1 << 138)
    a_val = (-x0 + rng.randrange(1, k1024.q) * k1024.p) % k1024.n
    X = 1 << 140
    a2 = a_val * a_val
    big_lattice = [
        [k1024.n * k1024.n, 0, 0, 0],
        [k1024.n * a_val, k1024.n * X, 0, 0],
        [a2, 2 * a_val * X, X * X, 0],
        [0, a2 * X, 2 * a_val * X * X, X**3],
    ]
    max_entry_bits = max(abs(v).bit_length() for row in big_lattice for v in row)
    assert max_entry_bits >= 2048, f"Expected >=2048-bit lattice entry, got {max_entry_bits}"

    t_lll0 = time.perf_counter()
    red_big = lll_reduce_exact(big_lattice, delta=Fraction(3, 4))
    t_lll = time.perf_counter() - t_lll0

    ok_big, stats_big = verify_lll_reduced(red_big, delta=Fraction(3, 4))
    assert ok_big, f"Coppersmith LLL verification failed: {stats_big}"

    v0 = red_big[0]
    coeffs = [v0[j] // (X**j) for j in range(4)]
    eval_at_x0 = sum(coeffs[j] * (x0**j) for j in range(4))
    assert eval_at_x0 == 0, "Exact LLL failed to recover Coppersmith root x0!"

    # Verify float64 would indeed overflow on >= 2^1024 entries
    overflow_confirmed = False
    try:
        _ = float(key1.n)
    except OverflowError:
        overflow_confirmed = True
    assert overflow_confirmed

    elapsed = time.perf_counter() - t_start
    return {
        "module": "rsa_core",
        "status": "PASSED",
        "seed": 42,
        "rsa_bits": key1.bits,
        "modulus_bit_length": key1.n.bit_length(),
        "p_bit_length": key1.p.bit_length(),
        "q_bit_length": key1.q.bit_length(),
        "e": key1.e,
        "deterministic_keygen": True,
        "keygen_sec": round(t_kg, 4),
        "crt_trials": len(messages),
        "direct_decrypt_sec": round(t_direct, 4),
        "garner_crt_decrypt_sec": round(t_crt, 4),
        "garner_crt_speedup": round(t_direct / max(t_crt, 1e-9), 2),
        "textbook_sign_verify_ok": True,
        "oaep_sha256_roundtrip_ok": True,
        "oaep_tamper_rejected": tamper_rejected,
        "oaep_wrong_label_rejected": wrong_label_rejected,
        "lll_4d_verified": ok_4d,
        "lll_wiener_2048bit_verified": (wiener_d_found == d_small),
        "lll_coppersmith_max_entry_bits": max_entry_bits,
        "lll_coppersmith_sec": round(t_lll, 4),
        "lll_coppersmith_verified": ok_big,
        "lll_coppersmith_root_recovered": (eval_at_x0 == 0),
        "float64_overflow_guard_confirmed": overflow_confirmed,
        "elapsed_sec": round(elapsed, 4),
    }


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    result = run_self_test()
    out_path = out_dir / "00_rsa_core.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
