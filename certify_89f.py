#!/usr/bin/env python3
"""Primary zero-float verifier for C_89f (3-color Ramsey multiplicity exponent UB).

Proves limsup_{t -> inf} (-log c_t^{(3)}) / t^2 <= G = 211/100 < log(33/4),
yielding c_t^{(3)} >= (4/33)^{t^2} = 8.25^{-t^2} for all sufficiently large t.
Improves live teorth/optimizationproblems constants/89f.md ([Sha2026-89f],
211381/100000 = 2.11381, base < 207/25 = 8.28, commit 493c2489c7ae).

Pure Python standard library only. Zero floating-point literals, imports, or ops.
Zero raw assert statements (safe under python3 -B -O -I -S -W error).
Binary fixed-point directed-rounding arithmetic at scale S = 2^96.
"""
from __future__ import annotations

from copy import deepcopy
from fractions import Fraction as F
from functools import lru_cache
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

S_BITS = 96
S = 1 << S_BITS
HALF = F(1, 2)
ZERO = F(0)
ONE = F(1)

HEADLINE_G = F(211, 100)
HEADLINE_BASE = F(33, 4)
PRIOR_MAIN_G = F(211381, 100000)
PRIOR_MAIN_BASE = F(207, 25)
EXPECTED_WITNESS_SHA256 = "3775a0334d8af597506dbcf3f142a157f532310f396f39ef483bf424935dfb77"

REQ_META_KEYS = {
    "constant", "G_num", "G_den", "base_num", "base_den",
    "L_num", "L_den", "f_num", "f_den", "v_lo_num", "v_lo_den",
    "v_hi_num", "v_hi_den", "s_lo_num", "s_lo_den", "p0_num", "p0_den",
    "d_bounds_num", "d_bounds_den", "n_lam", "scale_rate", "scale_book",
}


class CertificationError(ValueError):
    """Raised whenever any schema, domain, arithmetic, or inequality check fails."""


def require(cond: bool, label: str) -> None:
    if not cond:
        raise CertificationError(label)


def exact_int(x: object, label: str) -> int:
    require(type(x) is int, label)
    return x  # type: ignore[return-value]


def exact_frac(num: object, den: object, label: str) -> F:
    n = exact_int(num, label + " num")
    d = exact_int(den, label + " den")
    require(d > 0, label + " den > 0")
    return F(n, d)


def fact(n: int) -> int:
    out = 1
    for i in range(2, n + 1):
        out *= i
    return out


# ---------------------------------------------------------------------------
# Binary fixed-point directed-rounding elementary engine (S = 2^96)
# ---------------------------------------------------------------------------

def _atanh_series(n: int, d: int) -> int:
    """Lower-truncated 30-term atanh series for S * log(n / d), 1 <= n / d <= 2.

    Let x = (n - d) / (n + d) in [0, 1/3].
    Inductive floor-drift bound:
      t = floor(S*x) => e_t = S*x - t < 1.
      sq = floor(t^2 / S) => S*x^2 - sq <= 2*x*e_t + 1 < 5/3.
      With e_m = S*x^(2m+1) - z_m >= 0: e_0 < 1 < 2, and
      e_{m+1} <= (1/9)*e_m + (1/3)*(5/3) + 1 = e_m/9 + 14/9 < 16/9 < 2.
      Summing floor error (e_m/k + 1) over the 30 odd k = 1..59 gives < 36,
      doubled to < 72 ULPs; truncation tail 2*x^61/(61*(1-x^2)) <= 9/(4*61*3^61)
      is < 1 ULP (checked in check_constants). Total one-sided error < 73 << 1024.
    """
    t = (S * (n - d)) // (n + d)
    sq = (t * t) >> S_BITS
    z = t
    total = 0
    for k in range(1, 61, 2):
        total += z // k
        z = (z * sq) >> S_BITS
    return 2 * total


LN2_SERIES = _atanh_series(2, 1)
# One-sided per-call error cap (< 73 ULPs proved above; safe cap 1024 ULPs ~ 1.3e-26).
LOG_ERR = 1024


@lru_cache(maxsize=32768)
def _log_bin(n: int, d: int) -> tuple[int, int]:
    if n <= 0 or d <= 0:
        raise CertificationError("nonpositive logarithm argument")
    k = n.bit_length() - d.bit_length()
    if k < 0:
        n <<= -k
    elif k > 0:
        d <<= k
    if n < d:
        k -= 1
        n <<= 1
    v = _atanh_series(n, d) + k * LN2_SERIES
    lo_val = v + LOG_ERR * (k if k < 0 else 0)
    hi_val = v + LOG_ERR * (1 + (k if k > 0 else 0))
    return lo_val, hi_val


def lo(x: F) -> F:
    return F(_log_bin(x.numerator, x.denominator)[0], S)


def hi(x: F) -> F:
    return F(_log_bin(x.numerator, x.denominator)[1], S)


@lru_cache(maxsize=65536)
def _neg_exp_bin(n: int, d: int) -> tuple[int, int]:
    """Rigorous closed enclosure [a, b] for S * exp(-n / d), n >= 0, d > 0."""
    if n < 0 or d <= 0:
        raise CertificationError("invalid negative exponential argument")
    if n == 0:
        return S, S
    if n >= 74 * d:
        return 0, 1
    # Shift by 9 bits so x = n / (d * 512) < 74 / 512 < 1 / 4.
    # Even order 24 alternating Horner: P_24(x) > exp(-x) > P_24(x) - x^25 / 25!.
    # Since (1/4)^25 / 25! < 1 / S (checked in check_constants), subtracting 1 ULP gives lower bound.
    a = S
    b = S
    ds = d << 9
    for j in range(24, 0, -1):
        w = j * ds
        a, b = S + (-n * b) // w, S - (n * a) // w
    a -= 1
    if a < 0:
        a = 0
    for _ in range(9):
        a = (a * a) >> S_BITS
        b = -((-b * b) >> S_BITS)
    return a, (b if b <= S else S)


def em(x: F) -> F:
    return F(_neg_exp_bin(x.numerator, x.denominator)[0], S)


def ep(x: F) -> F:
    return F(_neg_exp_bin(x.numerator, x.denominator)[1], S)


def _L_enclosure(a: F, b: F, u: F) -> tuple[F, F]:
    """Rigorous enclosure [L_lo, L_hi] for L_{a,b}(u) = -u * log(1 - e^{-a/u} - e^{-b/u}), u > 0."""
    require(u > ZERO and a > ZERO and b > ZERO, "L_ab domain")
    ra = a / u
    rb = b / u
    mass_lo = ONE - ep(ra) - ep(rb)
    mass_hi = ONE - em(ra) - em(rb)
    require(mass_lo > ZERO and mass_hi > ZERO, "L_ab mass domain")
    return -u * hi(mass_hi), -u * lo(mass_lo)


@lru_cache(maxsize=8192)
def area_bin(a: F, b: F | None, u: F, n: int = 512) -> tuple[F, F]:
    """Rigorous enclosure [low, high] for int_0^u L_{a,b}(t) dt using quadratic mesh.

    Convexity: phi(x) = -log(1 - e^{-ax} - e^{-bx}) is strictly convex and decreasing
    on its positive-mass domain, so its perspective L(t) = t * phi(1/t) is strictly
    convex and increasing with lim_{t->0+} L(t) = 0. Midpoint lower-bounds and
    trapezoid upper-bounds the integral on every panel.
    """
    if type(n) is not int or n < 1 or u < ZERO or a <= ZERO or (b is not None and b <= ZERO):
        raise CertificationError("area domain")
    if u == ZERO:
        return ZERO, ZERO
    width = 2 * n * n
    ratios = [F(h, u) * width for h in (a, b) if h is not None]

    def val(v: int, upper: int) -> int:
        mass = S
        for hr in ratios:
            mass -= _neg_exp_bin(hr.numerator, hr.denominator * v)[upper]
        if mass <= 0:
            raise CertificationError("nonpositive integrand mass")
        return -v * _log_bin(mass, S)[1 - upper]

    left = 0
    low = 0
    high = 0
    old = 0
    for i in range(n - 1, -1, -1):
        right = width - 2 * i * i
        require((left + right) % 2 == 0, "even quadratic mesh nodes")
        end = val(right, 1)
        low += (right - left) * val((left + right) >> 1, 0)
        high += (right - left) * (old + end)
        old = end
        left = right
    scale = (u * u) * F(1, S * width * width)
    return low * scale, high * scale * HALF


def trap_upper_interval(a: F, b: F, u0: F, u1: F, panels: int = 64) -> F:
    """Rigorous upper bound on int_{u0}^{u1} L_{a,b}(t) dt via composite trapezoid (L convex)."""
    require(type(panels) is int and panels >= 1, "trap panels")
    require(ZERO < u0 < u1 <= ONE, "trap interval domain")
    step = (u1 - u0) * F(1, panels)
    y0 = _L_enclosure(a, b, u0)[1]
    y1 = _L_enclosure(a, b, u1)[1]
    acc = (y0 + y1) * HALF
    for j in range(1, panels):
        acc += _L_enclosure(a, b, u0 + step * j)[1]
    return acc * step


# ---------------------------------------------------------------------------
# Strict JSON loader (no floats, no NaN/Inf, no duplicate keys)
# ---------------------------------------------------------------------------

def _forbid_nonint(value: str) -> None:
    raise CertificationError("nonintegral JSON token: " + value)


def _unique_pairs(items: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for k, v in items:
        if k in out:
            raise CertificationError("duplicate JSON key: " + k)
        out[k] = v
    return out


def load_witness(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    try:
        data = json.loads(
            raw,
            parse_float=_forbid_nonint,
            parse_constant=_forbid_nonint,
            object_pairs_hook=_unique_pairs,
        )
    except CertificationError:
        raise
    except ValueError as exc:
        raise CertificationError("malformed JSON: " + str(exc)) from exc
    require(type(data) is dict, "top-level JSON must be dict")
    return data, digest


# ---------------------------------------------------------------------------
# Constants and Conlon benchmark checks
# ---------------------------------------------------------------------------

def check_constants(meta: dict) -> None:
    require(type(meta) is dict and set(meta) == REQ_META_KEYS, "meta keys")
    require(meta["constant"] == "C_89f", "meta constant id")

    # Verify binary fixed-point tail & cutoff inequalities rigorously
    require(S * 9 < 4 * 61 * (3 ** 61), "atanh tail bound")
    require(S < (4 ** 25) * fact(25), "exp Horner tail bound")
    require(S * (3 ** 74) < (8 ** 74), "exp cutoff bound")

    G = exact_frac(meta["G_num"], meta["G_den"], "meta G")
    base = exact_frac(meta["base_num"], meta["base_den"], "meta base")
    require(G > ZERO and base > ONE, "meta G/base positive")

    # Pin headline theorem: C_89f <= G <= 211/100 < log(base) <= log(33/4) < 211381/100000
    require(G <= HEADLINE_G, "headline G <= 211/100")
    require(base <= HEADLINE_BASE, "headline base <= 33/4")
    require(G < lo(base), "headline G < log(base)")
    require(hi(base) < PRIOR_MAIN_G, "log(base) must beat live main 211381/100000")
    require(G < PRIOR_MAIN_G, "must beat live main 211381/100000")
    require(base < PRIOR_MAIN_BASE, "base must beat 207/25 = 8.28")

    # Conlon (2012, Thm 5) 3-color recursion benchmark (see [Sha2026-89f] Part E):
    # Phi_2(h) = 2h + int_0^1 L_{h,h}(u) du is strictly convex on (log 2, inf),
    # so Phi_2(h0) < min(Phi_2(h0-d), Phi_2(h0+d)) brackets the unique minimizer h_*
    # and convexity yields Gamma_3 = Phi_2(h_*) >= 2*Phi_2(h0) - max(Phi_2(h0 +/- d)).
    low_vals: list[F] = []
    hi_vals: list[F] = []
    for delta in (-800, 0, 800):
        h = F(761700 + delta, 1000000)
        al, ah = area_bin(h, h, ONE, 1024)
        low_vals.append(2 * h + al)
        hi_vals.append(2 * h + ah)
    require(hi_vals[1] < min(low_vals[0], low_vals[2], lo(F(8322, 1000))), "Conlon upper bracket")
    require(2 * low_vals[1] - max(hi_vals[0], hi_vals[2]) > hi(F(8321, 1000)), "Conlon lower bracket")


# ---------------------------------------------------------------------------
# Book Lemma verifier (Part C + Part D + 3D Tensor Bernstein Red check)
# ---------------------------------------------------------------------------

def check_fee(p: F, J: int, z: F, y: F, a: F, b: F, c: F) -> None:
    """Verify Part D eq (1) strict menu feasibility for triple (a, b, c) with witnesses (y, z)."""
    require(ZERO < p < ONE and ZERO < y < ONE and ZERO < z < ONE, "fee p/y/z domain")
    require(a > ZERO and b > ZERO and c > ZERO, "fee a/b/c positive")
    require(a > -J * lo(p) - lo(ONE - y) + y * (ONE - z) / z, "active price")
    q = p + (ONE - p) * z
    divergence = q * hi(q / p) + (ONE - q) * hi(ONE - z)
    charge = -lo(y) - (ONE - z) * (ONE - y) + J * divergence
    mu_hi = ep(b) + ep(c)
    require(mu_hi < ONE, "alternative probability sum")
    require(-hi(mu_hi) > charge, "alternative price")


def verify_box(box: dict, meta: dict) -> tuple[int, int, dict]:
    req_keys = {
        "band", "J", "K", "d_max_num", "d_max_den", "ps", "g0", "g1", "gr0", "gr1",
        "c", "cg", "cq", "hg", "hb", "residue", "cap", "heat", "area", "winner", "red", "cuts",
    }
    require(type(box) is dict and set(box) == req_keys, "box keys")
    SB = exact_int(meta["scale_book"], "scale_book")
    require(SB > 0, "scale_book > 0")

    def num(x: object) -> F:
        return F(exact_int(x, "expected integer book value"), SB)

    J = exact_int(box["J"], "box J integer")
    K = exact_int(box["K"], "box K integer")
    require(J >= 1 and K >= 1, "box J, K >= 1")
    d_max = exact_frac(box["d_max_num"], box["d_max_den"], "box d_max")
    s0 = exact_frac(meta["s_lo_num"], meta["s_lo_den"], "meta s_lo")
    s1 = exact_frac(meta["f_num"], meta["f_den"], "meta f")
    p0 = exact_frac(meta["p0_num"], meta["p0_den"], "meta p0")
    ps = num(box["ps"])
    g0, g1 = num(box["g0"]), num(box["g1"])
    gr0, gr1 = num(box["gr0"]), num(box["gr1"])
    c_val, cg, cq = num(box["c"]), num(box["cg"]), num(box["cq"])
    hg, hb, tail = num(box["hg"]), num(box["hb"]), num(box["residue"])

    require(ZERO < s0 < s1 < ONE, "s range")
    require(ZERO < d_max < s0, "d_max range")
    require(s1 + d_max <= ONE, "x, y <= 1 required for Blue rescaling")
    require(ZERO < p0 < HALF, "p0 domain")
    y_min = s0 - d_max

    # Residual heat check for asymmetric Red suffix (hg, hb)
    require(hg > ZERO and hb > ZERO and ep(hg) + ep(hb) < ONE, "red suffix domain")
    require(area_bin(hg, hb, ONE, 1024)[1] <= tail, "red suffix area cap")

    # Heat planes check
    raw_heat = box["heat"]
    raw_area = box["area"]
    require(type(raw_heat) is list and type(raw_area) is list, "heat/area list")
    n_planes = len(raw_heat)
    require(n_planes >= K and len(raw_area) == n_planes, "heat/area length")
    heat: list[tuple[F, F]] = []
    for row in raw_heat:
        require(type(row) is list and len(row) == 2, "heat pair")
        heat.append((num(row[0]), num(row[1])))
    heights = [num(v) for v in raw_area]

    # Monotone nonincreasing A_0 >= ... >= A_{K-1}
    for i in range(K - 1):
        require(heat[i][0] >= heat[i + 1][0], "winner slope order")

    for (a_p, b_p), h_cap in zip(heat, heights, strict=True):
        require(a_p > ZERO and b_p > ZERO and ep(a_p) + ep(b_p) < ONE, "heat domain")
        # Alternate heat check: L_{A,B}(y_min) > B so Blue in Y pays <= g_win
        mass_hi = ONE - em(a_p / y_min) - em(b_p / y_min)
        require(mass_hi > ZERO, "alternate heat mass")
        require(-y_min * hi(mass_hi) > b_p, "alternate heat L(y_min) > B")
        require(area_bin(a_p, b_p, ONE, 1024)[1] <= h_cap, "plane area cap")

    # Winner & Red fee schedule checks at both endpoints d = -d_max and d = +d_max.
    # For fixed z, affine interpolation of (p, y, W_j, R_j, K) between d = +/- d_max
    # preserves Part D eq (1) throughout [-d_max, +d_max] by convexity of the RHS
    # (active price and KL divergence) and concavity of -log(e^{-b} + e^{-c}).
    raw_cap = box["cap"]
    require(type(raw_cap) is list and len(raw_cap) == 2, "cap pair")
    fees = [num(raw_cap[0]), num(raw_cap[1])]

    raw_win = box["winner"]
    raw_red = box["red"]
    require(type(raw_win) is list and len(raw_win) >= K and len(raw_win) % K == 0, "winner length")
    require(type(raw_red) is list and len(raw_red) >= 1, "red length")
    n_W = len(raw_win)
    n_R = len(raw_red)
    sb = n_W // K
    fee_checks = 0

    for side in range(2):
        d_val = d_max if side == 1 else -d_max
        p_val = p0 + ps * d_val
        require(ZERO < p_val < ONE, "endpoint p domain")

        # Winner schedule
        running = ZERO
        total_w = ZERO
        for j, row in enumerate(raw_win, 1):
            require(type(row) is list and len(row) == 5, "winner row shape")
            z_w = num(row[0])
            y_w = num(row[1 + side])
            b_w = num(row[3 + side])
            u_j = F(j, n_W)
            running += heat[(j - 1) // sb][0]
            a_price = (J * running) * F(1, j)
            c_price = c_val / u_j
            check_fee(p_val, J, z_w, y_w, a_price, b_w, c_price)
            fee_checks += 1
            total_w += b_w * (2 * j - 1)
        mw = total_w * F(1, 2 * n_W * n_W)

        # Red schedule
        total_r = ZERO
        for j, row in enumerate(raw_red, 1):
            require(type(row) is list and len(row) == 5, "red row shape")
            z_r = num(row[0])
            y_r = num(row[1 + side])
            a_r = num(row[3 + side])
            u_j = F(j, n_R)
            check_fee(p_val, J, z_r, y_r, a_r, cg / u_j, cq / u_j)
            fee_checks += 1
            total_r += a_r * (2 * j - 1)
        mr = total_r * F(1, 2 * n_R * n_R)
        require(mr <= fees[side], "red schedule cap")

        # Corner checks: b_i > 0 and winner budget < g_win(s) at s = s0, s1
        for s_val in (s0, s1):
            x_val = s_val + d_val
            y_val = s_val - d_val
            gw = g0 + g1 * s_val
            intercepts = [a_p * x_val + b_p * y_val + h_cap - gw for (a_p, b_p), h_cap in zip(heat, heights, strict=True)]
            require(min(intercepts) > ZERO, "stopping intercept positivity")
            win_sum = sum(intercepts[:K], ZERO)
            require(c_val * y_val + mw + (J * win_sum) * F(1, K) < gw, "winner budget")

    # 3D Tensor-Product Bernstein Red completion proof on [s0, s1] x [-d_max, +d_max] x [0, s1 + d_max]
    cuts = box["cuts"]
    require(type(cuts) is list and len(cuts) >= 1, "cuts list")
    n_panels = len(cuts)
    mesh = list(product(range(3), repeat=3))
    T_max = s1 + d_max
    bern3d_count = 0

    for panel, cut in enumerate(cuts):
        require(type(cut) is list and len(cut) >= 1, "cut panel list")
        n_cuts = len(cut)
        for idx in cut:
            require(type(idx) is int and 0 <= idx <= n_planes, "cut plane index")
        freq = [0] * (n_planes + 1)
        wt = [0] * (n_planes + 1)
        for m, idx in enumerate(cut):
            freq[idx] += 1
            wt[idx] += 2 * m + 1
        coeff_num = sum((wt[p + 1] * heat[p][0] for p in range(n_planes)), ZERO)
        coeff = coeff_num * F(1, 2 * n_cuts * n_cuts)
        inv_nc = F(1, n_cuts)

        values: dict[tuple[int, int, int], list[F]] = {}
        for key in mesh:
            i_ax, j_ax, k_ax = key
            s_val = s0 + (s1 - s0) * F(i_ax, 2)
            d_val = d_max * (j_ax - 1)
            t_val = T_max * F(2 * panel + k_ax, 2 * n_panels)
            x_val = s_val + d_val
            y_val = s_val - d_val
            r_val = x_val - t_val
            gw = g0 + g1 * s_val
            gr = gr0 + gr1 * s_val
            cap_v = (fees[0] * (2 - j_ax) + fees[1] * j_ax) * HALF
            b_vec = [a_p * x_val + b_p * y_val + h_cap - gw for (a_p, b_p), h_cap in zip(heat, heights, strict=True)]
            fb_sum = sum((freq[p + 1] * b_vec[p] for p in range(n_planes)), ZERO)
            credit = t_val * (t_val * coeff - fb_sum * inv_nc)
            bill = (cg + y_val * cq + cap_v * t_val) * t_val - J * credit
            base_loss = bill + r_val * (hg + hb * y_val + r_val * tail) - gr
            values[key] = [base_loss] + [
                base_loss + r_val * (heat[p][0] * t_val - b_vec[p]) for p in range(n_planes)
            ]

        for axis in range(3):
            for key in mesh:
                if key[axis] != 1:
                    continue
                k0 = key[:axis] + (0,) + key[axis + 1:]
                k2 = key[:axis] + (2,) + key[axis + 1:]
                v0, v1, v2 = values[k0], values[key], values[k2]
                values[key] = [2 * m_v - (l_v + r_v) * HALF for l_v, m_v, r_v in zip(v0, v1, v2, strict=True)]

        for row in values.values():
            if max(row) >= ZERO:
                raise CertificationError(f"red 3D Bernstein failed band={box['band']} panel={panel}")
            bern3d_count += len(row)

    require(bern3d_count > 0 and fee_checks > 0, "non-vacuous box certification")
    info = {
        "g0": g0, "g1": g1, "gr0": gr0, "gr1": gr1,
        "d_max": d_max, "s0": s0, "s1": s1, "p0": p0,
    }
    return fee_checks, bern3d_count, info


# ---------------------------------------------------------------------------
# Prefix & Forced-Walk 1D / 2D Tensor Bernstein Verifier (Part B)
# ---------------------------------------------------------------------------

def _bern1d_max(f0: F, fm: F, f1: F) -> F:
    mid_c = 2 * fm - (f0 + f1) * HALF
    return max(f0, f1, mid_c)


def _bern2d_max(grid: list[list[F]]) -> F:
    c = [row[:] for row in grid]
    for j in range(3):
        c[1][j] = 2 * c[1][j] - (c[0][j] + c[2][j]) * HALF
    for i in range(3):
        c[i][1] = 2 * c[i][1] - (c[i][0] + c[i][2]) * HALF
    return max(c[i][j] for i in range(3) for j in range(3))


def verify_prefix(pref: dict, meta: dict, box_infos: list[dict]) -> tuple[int, F]:
    require(type(pref) is dict and set(pref) == {"kappa", "rows"}, "prefix keys")
    SR = exact_int(meta["scale_rate"], "scale_rate")
    require(SR > 0, "scale_rate > 0")
    G = exact_frac(meta["G_num"], meta["G_den"], "meta G")
    L = exact_frac(meta["L_num"], meta["L_den"], "meta L")
    SF = exact_frac(meta["f_num"], meta["f_den"], "meta f")
    v_lo = exact_frac(meta["v_lo_num"], meta["v_lo_den"], "meta v_lo")
    v_hi = exact_frac(meta["v_hi_num"], meta["v_hi_den"], "meta v_hi")
    s_lo = exact_frac(meta["s_lo_num"], meta["s_lo_den"], "meta s_lo")
    p0 = exact_frac(meta["p0_num"], meta["p0_den"], "meta p0")
    require(ZERO < L < ONE, "prefix L in (0, 1)")
    require(ZERO <= v_lo < v_hi <= L, "window bounds in [0, L]")
    require(ZERO < s_lo < SF < ONE, "s_lo, f in (0, 1)")
    require(ZERO < p0 < HALF, "p0 domain")

    d_nums = meta["d_bounds_num"]
    d_den = exact_int(meta["d_bounds_den"], "d_bounds_den")
    n_lam = exact_int(meta["n_lam"], "n_lam")
    require(d_den > 0, "d_bounds_den > 0")
    require(type(d_nums) is list and len(d_nums) == 4, "d_bounds_num list")
    for x in d_nums:
        exact_int(x, "d_bounds_num int")
    require(d_nums[0] == 0, "d_bounds starts at 0")
    require(1 <= n_lam <= 1024, "n_lam range")
    d_bounds = [F(x, d_den) for x in d_nums]
    for m in range(3):
        require(d_bounds[m] < d_bounds[m + 1], "d_bounds strictly increasing")
        require(box_infos[m]["d_max"] == d_bounds[m + 1], "box d_max mismatch with d_bounds")
        require(box_infos[m]["s0"] == s_lo and box_infos[m]["s1"] == SF, "box s-range mismatch")
        require(box_infos[m]["p0"] == p0, "box p0 mismatch")
    d3 = d_bounds[3]

    # Forced-green step fee upper bound Q_hi >= -log(1 - 2 p0) > 0
    green_dens = ONE - 2 * p0
    require(ZERO < green_dens < ONE, "green density in (0, 1)")
    Q_hi = -lo(green_dens)
    require(Q_hi > ZERO, "forced-walk Q_hi positive")

    # Ordinary completion at w = E with scaled rate E * kappa
    kappa = F(exact_int(pref["kappa"], "kappa int"), SR)
    require(kappa > ZERO and 2 * ep(kappa) < ONE, "kappa domain")
    # Endpoint slope check for non-green outputs at w = E: y in [SF - d3, SF + d3]
    edge_y = SF - d3
    require(edge_y > ZERO and SF + d3 <= ONE, "w=E edge_y range")
    edge_mass_hi = ONE - 2 * em(kappa / edge_y)
    require(edge_mass_hi > ZERO and -edge_y * hi(edge_mass_hi) > kappa, "kappa endpoint slope L(f-d3) > kappa")
    end_kap = 2 * kappa * SF + area_bin(kappa, kappa, ONE, 512)[1]

    rows = pref["rows"]
    require(type(rows) is list and len(rows) >= 1, "prefix rows list")
    require((L * 1000).denominator == 1 and (v_lo * 1000).denominator == 1 and (v_hi * 1000).denominator == 1, "milli grid")
    L_milli = int(L * 1000)
    v_lo_milli = int(v_lo * 1000)
    v_hi_milli = int(v_hi * 1000)

    cursor = 0
    checks = 0
    worst_val: F | None = None

    def record(val: F, label: str) -> None:
        nonlocal checks, worst_val
        require(val < G, label)
        if worst_val is None or val > worst_val:
            worst_val = val
        checks += 1

    for row in rows:
        req_rkeys = {"a", "b", "inner", "h", "k", "ka", "kb", "ao", "bo"}
        require(type(row) is dict and set(row) == req_rkeys, "prefix row keys")
        for rk in req_rkeys:
            exact_int(row[rk], "prefix row int")
        ai, bi, inner = row["a"], row["b"], row["inner"]
        require(cursor == ai < bi <= L_milli, "prefix partition coverage")
        require(not (ai < v_lo_milli < bi) and not (ai < v_hi_milli < bi), "window cut alignment")
        require(inner in (0, 1), "inner flag")
        if inner == 1:
            require(v_lo_milli <= ai and bi <= v_hi_milli, "inner inside window")
        else:
            require(bi <= v_lo_milli or ai >= v_hi_milli, "outer outside window")
        cursor = bi

        a = F(ai, 1000)
        b = F(bi, 1000)
        mid = (a + b) * HALF
        h_rate = F(row["h"], SR)
        require(h_rate > ZERO and 2 * ep(h_rate) < ONE, "prefix h domain")

        # Concave tangent upper bound on P_h(v) = h*(L - v) + int_{1-v}^1 L_{h,h}(u) du.
        # Clamp tangent point tm inside (0, 1) (here [0.002, 0.518]) so 0 < 1 - tm < 1.
        # Since v in [0, L] subset [0, 1) and tm in (0, 1), |v - tm| < 1, so for both signs
        # of (v - tm), (L(1-tm) - h)*(v - tm) <= (lh_hi - h)*(v - tm) + (lh_hi - lh_lo).
        tm = min(F(518, 1000), max(F(2, 1000), mid))
        int_h = trap_upper_interval(h_rate, h_rate, ONE - tm, ONE, 64)
        lh_lo, lh_hi = _L_enclosure(h_rate, h_rate, ONE - tm)
        slope_h = lh_hi - h_rate
        const_h = int_h + h_rate * (L - tm) - slope_h * tm + (lh_hi - lh_lo)

        def Ph_tan(v: F) -> F:
            return const_h + slope_h * v

        if inner == 0:
            k_rate = F(row["k"], SR)
            require(k_rate > ZERO and 2 * ep(k_rate) < ONE, "outer k domain")
            ik = area_bin(k_rate, k_rate, ONE, 512)[1]

            def f_out(v: F) -> F:
                u = ONE - v
                s = ONE - (L - v) * HALF
                return Ph_tan(v) + 2 * k_rate * s * u + ik * u * u

            record(_bern1d_max(f_out(a), f_out(mid), f_out(b)), f"outer budget [{ai},{bi}]")
        else:
            # Domain, P_other argument domain, & window uniqueness checks on [a, b]
            for vv in (a, b):
                uu = ONE - vv
                require(uu > ZERO, "window U > 0")
                ss = ONE - (L - vv) * HALF
                ee = ss / SF
                require(s_lo <= ss / uu <= SF, "window s/u bounds")
                require(ZERO < ss - d3 * ee and ss + d3 * ee <= ONE, "P_other u_end domain")
                # Both other prefix counts strictly exceed v_hi when |D| <= d3*E => unique window color
                require((L - vv) * HALF - d3 * ee > v_hi, "window uniqueness")

            # 1. Imbalance ordinary completion (|D| > d3 * E) with paired (ka, kb) & (kb, ka), 0 < ka <= kb
            ka = F(row["ka"], SR)
            kb = F(row["kb"], SR)
            require(ZERO < ka <= kb and ep(ka) + ep(kb) < ONE, "imbalance (ka, kb) domain")
            iab = area_bin(ka, kb, ONE, 512)[1]
            Ea = (ONE - (L - a) * HALF) / SF
            require(Ea > ZERO and ONE - b > ZERO and L - a > ZERO, "sav3 positivity")
            sav3 = 2 * (ONE - b) * (d3 * Ea) * (d3 * Ea) / (L - a)

            def f_imb(v: F) -> F:
                u = ONE - v
                s = ONE - (L - v) * HALF
                e = s / SF
                return Ph_tan(v) + u * ((ka + kb) * s - (kb - ka) * d3 * e) + iab * u * u - sav3

            record(_bern1d_max(f_imb(a), f_imb(mid), f_imb(b)), f"imbalance budget [{ai},{bi}]")

            # 2. Concave tangent upper bound on P_other(v, Dj) at u_m = S(mid) + d3 * E(mid)
            ao = F(row["ao"], SR)
            bo = F(row["bo"], SR)
            require(ao > ZERO and bo > ZERO and ep(ao) + ep(bo) < ONE, "P_other (ao, bo) domain")
            Sm = ONE - (L - mid) * HALF
            Em = Sm / SF
            um = Sm + d3 * Em
            require(ZERO < um < ONE, "P_other tangent u_m domain")
            F_um = trap_upper_interval(ao, bo, um, ONE, 64)
            lo_um, hi_um = _L_enclosure(ao, bo, um)
            # Global concave tangent on (0, 1]: since u_end, um in (0, 1], |u_end - um| < 1.

            def P_oth_tan(v: F, Dj: F) -> F:
                s = ONE - (L - v) * HALF
                u_end = s + Dj
                return ao * v + bo * ((L - v) * HALF + Dj) + F_um - lo_um * (u_end - um) + (hi_um - lo_um)

            # 3. 2D Tensor Bernstein forced-walk + book checks across all 3 bands and n_lam panels
            vs = (a, mid, b)
            for m in range(3):
                dm = d_bounds[m]
                dmp = d_bounds[m + 1]
                savm = 2 * (ONE - b) * (dm * Ea) * (dm * Ea) / (L - a)
                bi_m = box_infos[m]
                g0_m, g1_m = bi_m["g0"], bi_m["g1"]
                gr0_m, gr1_m = bi_m["gr0"], bi_m["gr1"]
                for ql in range(n_lam):
                    l0 = F(ql, n_lam)
                    l1 = F(ql + 1, n_lam)
                    gmat: list[list[F]] = [[ZERO, ZERO, ZERO] for _ in range(3)]
                    bm_mat: list[list[F]] = [[ZERO, ZERO, ZERO] for _ in range(3)]
                    bp_mat: list[list[F]] = [[ZERO, ZERO, ZERO] for _ in range(3)]
                    rm_mat: list[list[F]] = [[ZERO, ZERO, ZERO] for _ in range(3)]
                    rp_mat: list[list[F]] = [[ZERO, ZERO, ZERO] for _ in range(3)]
                    for iv in range(3):
                        vv = vs[iv]
                        uu = ONE - vv
                        ss = ONE - (L - vv) * HALF
                        ee = ss / SF
                        p_h_v = Ph_tan(vv) - savm
                        p_om = P_oth_tan(vv, -dmp * ee)
                        p_op = P_oth_tan(vv, dmp * ee)
                        for il in range(3):
                            lam = l0 + (l1 - l0) * F(il, 2)
                            ww = (ONE - lam) * ee + lam * uu
                            gw_t = g0_m * ww * ww + g1_m * ww * ss
                            gr_t = gr0_m * ww * ww + gr1_m * ww * ss
                            gmat[iv][il] = p_h_v + Q_hi * (uu * uu - ww * ww) * HALF + gw_t
                            bm_mat[iv][il] = p_om + Q_hi * (uu - ww) * (ss - dmp * ee) + gw_t
                            bp_mat[iv][il] = p_op + Q_hi * (uu - ww) * (ss + dmp * ee) + gw_t
                            rm_mat[iv][il] = p_om + Q_hi * (uu - ww) * (ss - dmp * ee) + gr_t
                            rp_mat[iv][il] = p_op + Q_hi * (uu - ww) * (ss + dmp * ee) + gr_t
                    record(_bern2d_max(gmat), f"green book band={m} [{ai},{bi}] lam={ql}")
                    record(_bern2d_max(bm_mat), f"blue- book band={m} [{ai},{bi}] lam={ql}")
                    record(_bern2d_max(bp_mat), f"blue+ book band={m} [{ai},{bi}] lam={ql}")
                    record(_bern2d_max(rm_mat), f"red- book band={m} [{ai},{bi}] lam={ql}")
                    record(_bern2d_max(rp_mat), f"red+ book band={m} [{ai},{bi}] lam={ql}")

            # 4. Ordinary completion at w = E (Green + non-green at +/- d3 * E)
            def f_eg(v: F) -> F:
                u = ONE - v
                s = ONE - (L - v) * HALF
                e = s / SF
                return Ph_tan(v) + Q_hi * (u * u - e * e) * HALF + e * e * end_kap

            def f_eo(v: F, sgn: int) -> F:
                u = ONE - v
                s = ONE - (L - v) * HALF
                e = s / SF
                Dj = d3 * e if sgn > 0 else -d3 * e
                return P_oth_tan(v, Dj) + Q_hi * (u - e) * (s + Dj) + e * e * end_kap

            record(_bern1d_max(f_eg(a), f_eg(mid), f_eg(b)), f"end green [{ai},{bi}]")
            record(_bern1d_max(f_eo(a, -1), f_eo(mid, -1), f_eo(b, -1)), f"end other- [{ai},{bi}]")
            record(_bern1d_max(f_eo(a, 1), f_eo(mid, 1), f_eo(b, 1)), f"end other+ [{ai},{bi}]")

    require(cursor == L_milli, "prefix incomplete coverage")
    require(worst_val is not None and checks > 0, "non-vacuous prefix checks")
    return checks, worst_val  # type: ignore[return-value]


def verify_all(data: dict) -> dict:
    require(type(data) is dict and set(data) == {"meta", "prefix", "boxes"}, "top-level keys")
    meta = data["meta"]
    check_constants(meta)
    raw_boxes = data["boxes"]
    require(type(raw_boxes) is list and len(raw_boxes) == 3, "expected 3 band boxes")

    total_fees = 0
    total_bern3d = 0
    box_infos: list[dict] = []
    for idx, box in enumerate(raw_boxes):
        require(type(box) is dict and box.get("band") == idx, "box band index order")
        fc, bc, info = verify_box(box, meta)
        total_fees += fc
        total_bern3d += bc
        box_infos.append(info)

    pref_checks, worst_pref = verify_prefix(data["prefix"], meta, box_infos)
    return {
        "G": exact_frac(meta["G_num"], meta["G_den"], "meta G"),
        "base": exact_frac(meta["base_num"], meta["base_den"], "meta base"),
        "fee_checks": total_fees,
        "bern3d_coeffs": total_bern3d,
        "prefix_checks": pref_checks,
        "worst_prefix": worst_pref,
    }


# ---------------------------------------------------------------------------
# Planted-Error Negative Controls (16 targeted mutations with expected labels)
# ---------------------------------------------------------------------------

def run_negative_controls(base_data: dict) -> list[tuple[str, str]]:
    def mutate_G_too_small(d: dict) -> None:
        d["meta"]["G_num"] = 21098
        d["meta"]["G_den"] = 10000  # <= 211/100, below achieved max 2.109964

    def mutate_base_too_small(d: dict) -> None:
        d["meta"]["base_num"] = 824
        d["meta"]["base_den"] = 100  # <= 33/4, log(8.24) = 2.10900 < G = 2.11

    def mutate_G_above_headline(d: dict) -> None:
        d["meta"]["G_num"] = 21101
        d["meta"]["G_den"] = 10000  # exceeds pinned 211/100

    def mutate_base_above_headline(d: dict) -> None:
        d["meta"]["base_num"] = 3301
        d["meta"]["base_den"] = 400  # exceeds pinned 33/4

    def mutate_prefix_gap(d: dict) -> None:
        d["prefix"]["rows"][5]["b"] -= 1

    def mutate_inner_flag(d: dict) -> None:
        for r in d["prefix"]["rows"]:
            if r["inner"] == 1:
                r["inner"] = 0
                break

    def mutate_n_lam_zero(d: dict) -> None:
        d["meta"]["n_lam"] = 0

    def mutate_p0_zero(d: dict) -> None:
        d["meta"]["p0_num"] = 0

    def mutate_ka_gt_kb(d: dict) -> None:
        for r in d["prefix"]["rows"]:
            if r["inner"] == 1:
                r["ka"], r["kb"] = r["kb"] + 100, r["ka"]
                break

    def mutate_kappa_slope(d: dict) -> None:
        d["prefix"]["kappa"] = 100000  # 2*e^-1 < 1 ok, but L(0.849) = 0.813 < 1.0

    def mutate_slope_order(d: dict) -> None:
        h = d["boxes"][0]["heat"]
        h[0], h[1] = h[1], h[0]

    def mutate_area_cap(d: dict) -> None:
        d["boxes"][0]["area"][0] -= 5000000

    def mutate_winner_fee(d: dict) -> None:
        d["boxes"][1]["winner"][50][3] -= 100000

    def mutate_red_cap(d: dict) -> None:
        d["boxes"][2]["cap"][1] -= 500000

    def mutate_cuts_tamper(d: dict) -> None:
        d["boxes"][2]["cuts"][20] = [0] * len(d["boxes"][2]["cuts"][20])

    def mutate_gred_lower(d: dict) -> None:
        d["boxes"][2]["gr0"] -= 5000000

    cases = [
        ("NC01_G_below_certified_max", mutate_G_too_small, "green book"),
        ("NC02_base_below_exp_G", mutate_base_too_small, "headline G < log(base)"),
        ("NC03_G_above_headline", mutate_G_above_headline, "headline G <= 211/100"),
        ("NC04_base_above_headline", mutate_base_above_headline, "headline base <= 33/4"),
        ("NC05_prefix_coverage_gap", mutate_prefix_gap, "prefix partition coverage"),
        ("NC06_inner_flag_tamper", mutate_inner_flag, "outer outside window"),
        ("NC07_n_lam_zero", mutate_n_lam_zero, "n_lam range"),
        ("NC08_p0_nonpositive", mutate_p0_zero, "p0 domain"),
        ("NC09_imbalance_ka_gt_kb", mutate_ka_gt_kb, "imbalance (ka, kb) domain"),
        ("NC10_kappa_slope_violated", mutate_kappa_slope, "kappa endpoint slope"),
        ("NC11_winner_slope_order", mutate_slope_order, "winner slope order"),
        ("NC12_plane_area_undercut", mutate_area_cap, "plane area cap"),
        ("NC13_winner_fee_violation", mutate_winner_fee, "alternative price"),
        ("NC14_red_cap_undercut", mutate_red_cap, "red schedule cap"),
        ("NC15_red_cuts_zeroed", mutate_cuts_tamper, "red 3D Bernstein failed"),
        ("NC16_gred_ceiling_lowered", mutate_gred_lower, "red 3D Bernstein failed"),
    ]
    results: list[tuple[str, str]] = []
    for name, fn, expected in cases:
        tampered = deepcopy(base_data)
        fn(tampered)
        rejected = False
        reason = ""
        try:
            verify_all(tampered)
        except CertificationError as exc:
            rejected = True
            reason = str(exc)
        require(rejected, f"NEGATIVE CONTROL FAILED TO REJECT: {name}")
        require(expected in reason, f"NEGATIVE CONTROL WRONG REASON ({name}): got {reason!r}, expected {expected!r}")
        results.append((name, reason))

    # Also verify trap_upper_interval rejects nonpositive panel count
    trap_rejected = False
    try:
        trap_upper_interval(ONE, ONE, HALF, ONE, panels=-1)
    except CertificationError as exc:
        trap_rejected = "trap panels" in str(exc)
    require(trap_rejected, "trap_upper_interval failed to reject panels=-1")
    results.append(("NC17_trap_negative_panels", "trap panels"))
    return results


def _fmt_ceil_6(x: F) -> str:
    """Outward (ceiling) 6-decimal display for an exact Fraction upper bound."""
    num = x.numerator * 1000000
    den = x.denominator
    scaled = -((-num) // den)
    sign = "-" if scaled < 0 else ""
    mag = -scaled if scaled < 0 else scaled
    return f"{sign}{mag // 1000000}.{mag % 1000000:06d}"


def main() -> int:
    here = Path(__file__).resolve().parent
    custom_path = len(sys.argv) > 1
    witness_path = Path(sys.argv[1]) if custom_path else here / "witness_89f.json"
    data, digest = load_witness(witness_path)
    if not custom_path:
        require(digest == EXPECTED_WITNESS_SHA256, "default witness SHA-256 mismatch")
    res = verify_all(data)
    nc_results = run_negative_controls(data)

    wp_str = _fmt_ceil_6(res["worst_prefix"])
    print("PRIMARY ZERO-FLOAT CERTIFICATION PASSED (C_89f)")
    print(f"  witness_sha256 : {digest}")
    print(f"  headline_G     : {res['G'].numerator}/{res['G'].denominator} (< log({res['base'].numerator}/{res['base'].denominator}))")
    print(f"  worst_prefix   : <= {wp_str} (rounded up; exact rational strictly < {res['G'].numerator}/{res['G'].denominator})")
    print(f"  prefix_checks  : {res['prefix_checks']} (1D + 2D tensor Bernstein)")
    print(f"  fee_endpoints  : {res['fee_checks']} (Part D winner + red)")
    print(f"  bern3d_coeffs  : {res['bern3d_coeffs']} (3D tensor Bernstein red completion)")
    print(f"  neg_controls   : {len(nc_results)}/{len(nc_results)} REJECTED (label-matched)")
    for name, reason in nc_results:
        print(f"    [REJECTED] {name}: {reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
