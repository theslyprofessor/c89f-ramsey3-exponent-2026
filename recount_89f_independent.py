#!/usr/bin/env python3
"""Independent zero-float recount verifier for C_89f (zero shared code with certify_89f.py).

Independent verification stack:
  - Decimal fixed-point arithmetic at scale D = 10^28 (vs binary 2^96 in primary)
  - Pure-integer Newton isqrt + 4x halving + alternating Mercator log (vs binary atanh)
  - Forward alternating Taylor exp(-x) with explicit directed rounding (vs backward Horner)
  - Uniform quadrature mesh (vs quadratic mesh)
  - Integral-difference + chord majorant for P_h(v) (vs midpoint tangent)
  - Direct tensor-product box polarized blossom for 1D, 2D, and 3D polynomials (vs value-to-Bernstein)

Pure Python standard library only. Zero floats, zero math import, zero raw assert.
Safe under python3 -B -O -I -S -W error.
"""
from __future__ import annotations

from copy import deepcopy
from fractions import Fraction as Q
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

D = 10 ** 28
HALF = Q(1, 2)
Z0 = Q(0)
U1 = Q(1)

HEADLINE_G = Q(211, 100)
HEADLINE_BASE = Q(33, 4)
PRIOR_MAIN_G = Q(211381, 100000)
PRIOR_MAIN_BASE = Q(207, 25)
EXPECTED_WITNESS_SHA256 = "3775a0334d8af597506dbcf3f142a157f532310f396f39ef483bf424935dfb77"

REQ_META_KEYS = {
    "constant", "G_num", "G_den", "base_num", "base_den",
    "L_num", "L_den", "f_num", "f_den", "v_lo_num", "v_lo_den",
    "v_hi_num", "v_hi_den", "s_lo_num", "s_lo_den", "p0_num", "p0_den",
    "d_bounds_num", "d_bounds_den", "n_lam", "scale_rate", "scale_book",
}

REQ_BOX_KEYS = {
    "band", "J", "K", "d_max_num", "d_max_den", "ps", "g0", "g1", "gr0", "gr1",
    "c", "cg", "cq", "hg", "hb", "residue", "cap", "heat", "area", "winner", "red", "cuts",
}


class RecountError(ValueError):
    """Raised on any failed recount invariant or schema violation."""


def must(cond: bool, msg: str) -> None:
    if not cond:
        raise RecountError(msg)


def must_int(x: object, msg: str) -> int:
    must(type(x) is int, msg)
    return x  # type: ignore[return-value]


def must_frac(num: object, den: object, msg: str) -> Q:
    n = must_int(num, msg + " num")
    d = must_int(den, msg + " den")
    must(d > 0, msg + " den > 0")
    return Q(n, d)


def isqrt_floor(n: int) -> int:
    """Exact floor(sqrt(n)) via pure-integer Newton iteration (no math import)."""
    if n < 0:
        raise RecountError("negative isqrt")
    if n < 2:
        return n
    x = 1 << ((n.bit_length() + 1) >> 1)
    while True:
        y = (x + n // x) >> 1
        if y >= x:
            return x
        x = y


def isqrt_ceil(n: int) -> int:
    r = isqrt_floor(n)
    return r if r * r == n else r + 1


def ceil_div(a: int, b: int) -> int:
    """Exact ceil(a / b) for integer a and positive integer b."""
    must(b > 0, "ceil_div positive denom")
    return -((-a) // b)


def fact_int(n: int) -> int:
    p = 1
    for k in range(2, n + 1):
        p *= k
    return p


# ---------------------------------------------------------------------------
# Decimal fixed-point directed-rounding elementary engine (D = 10^28)
# ---------------------------------------------------------------------------

def _mercator_bounds(u_lo: int, u_hi: int) -> tuple[int, int]:
    """Directed closed bounds on D * log(1 + u) for 0 <= u_lo/D <= u <= u_hi/D < 1/16.

    Uses alternating Mercator series with monotonically decreasing terms (u < 1):
      M_26(u_lo) <= log(1 + u_lo) <= log(1 + u) <= log(1 + u_hi) <= M_25(u_hi).
    Tightness: (1/16)^26 / 26 < 2 * 10^-33 << 10^-28.
    """
    must(0 <= u_lo <= u_hi < D // 16, "mercator u range")
    pl = u_lo
    ph = u_lo
    acc_lo = u_lo
    for k in range(2, 27):
        pl = (pl * u_lo) // D
        ph = ceil_div(ph * u_lo, D)
        if k % 2 == 0:
            acc_lo -= ceil_div(ph, k)
        else:
            acc_lo += pl // k

    ql = u_hi
    qh = u_hi
    acc_hi = u_hi
    for k in range(2, 26):
        ql = (ql * u_hi) // D
        qh = ceil_div(qh * u_hi, D)
        if k % 2 == 0:
            acc_hi -= ql // k
        else:
            acc_hi += ceil_div(qh, k)

    return acc_lo, acc_hi


def _log_unit_interval(n: int, d: int) -> tuple[int, int]:
    """Directed closed bounds [lo, hi] for D * log(n / d) with 1 <= n / d <= 2."""
    a_lo = (n * D) // d
    a_hi = ceil_div(n * D, d)
    # 4 directed square-root brackets -> argument in [1, 2^(1/16)] subset [1, 1 + 1/16)
    for _ in range(4):
        a_lo = isqrt_floor(a_lo * D)
        a_hi = isqrt_ceil(a_hi * D)
    u_lo = a_lo - D
    u_hi = a_hi - D
    if u_lo < 0:
        u_lo = 0
    m_lo, m_hi = _mercator_bounds(u_lo, u_hi)
    return 16 * m_lo, 16 * m_hi


LN2_LO, LN2_HI = _log_unit_interval(2, 1)


@lru_cache(maxsize=32768)
def _dlog(n: int, d: int) -> tuple[int, int]:
    if n <= 0 or d <= 0:
        raise RecountError("nonpositive log")
    k = n.bit_length() - d.bit_length()
    if k < 0:
        n <<= -k
    elif k > 0:
        d <<= k
    if n < d:
        k -= 1
        n <<= 1
    r_lo, r_hi = _log_unit_interval(n, d)
    if k >= 0:
        return r_lo + k * LN2_LO, r_hi + k * LN2_HI
    return r_lo + k * LN2_HI, r_hi + k * LN2_LO


def log_lo(x: Q) -> Q:
    return Q(_dlog(x.numerator, x.denominator)[0], D)


def log_hi(x: Q) -> Q:
    return Q(_dlog(x.numerator, x.denominator)[1], D)


@lru_cache(maxsize=65536)
def _dexp_neg(n: int, d: int) -> tuple[int, int]:
    """Directed closed bounds [lo, hi] for D * exp(-n / d), n >= 0, d > 0 via forward Taylor."""
    if n < 0 or d <= 0:
        raise RecountError("invalid exp argument")
    if n == 0:
        return D, D
    if n >= 70 * d:
        return 0, 1
    # Halve 8 times: y = n / (256 * d) < 70 / 256 < 3/10 < 1.
    # Alternating Taylor series with decreasing terms: T_27(y) <= exp(-y) <= T_26(y).
    ds = d << 8
    t_lo = D
    t_hi = D
    sum_lo = D
    sum_hi = D
    for k in range(1, 28):
        denom = k * ds
        t_lo = (t_lo * n) // denom
        t_hi = ceil_div(t_hi * n, denom)
        if k % 2 == 1:
            sum_lo -= t_hi
            if k <= 26:
                sum_hi -= t_lo
        else:
            sum_lo += t_lo
            if k <= 26:
                sum_hi += t_hi
    if sum_lo < 0:
        sum_lo = 0
    if sum_hi > D:
        sum_hi = D
    for _ in range(8):
        sum_lo = (sum_lo * sum_lo) // D
        sum_hi = ceil_div(sum_hi * sum_hi, D)
        if sum_hi > D:
            sum_hi = D
    return sum_lo, sum_hi


def exp_neg_lo(x: Q) -> Q:
    """Lower bound on exp(-x) for rational x >= 0."""
    return Q(_dexp_neg(x.numerator, x.denominator)[0], D)


def exp_neg_hi(x: Q) -> Q:
    """Upper bound on exp(-x) for rational x >= 0."""
    return Q(_dexp_neg(x.numerator, x.denominator)[1], D)


def L_dec_bounds(a: Q, b: Q, u: Q) -> tuple[Q, Q]:
    """Directed closed bounds on L_{a,b}(u) = -u * log(1 - e^{-a/u} - e^{-b/u}), u > 0."""
    must(u > Z0 and a > Z0 and b > Z0, "L_dec domain")
    m_lo = U1 - exp_neg_hi(a / u) - exp_neg_hi(b / u)
    m_hi = U1 - exp_neg_lo(a / u) - exp_neg_lo(b / u)
    must(m_lo > Z0 and m_hi > Z0, "L_dec mass")
    return -u * log_hi(m_hi), -u * log_lo(m_lo)


@lru_cache(maxsize=8192)
def area_uniform_dec(a: Q, b: Q, u: Q, panels: int = 512) -> tuple[Q, Q]:
    """Directed closed enclosure [low, high] for int_0^u L_{a,b}(t) dt on a UNIFORM mesh.

    Convexity: phi(x) = -log(1 - e^{-ax} - e^{-bx}) is strictly convex and decreasing
    for positive mass, so its perspective L(t) = t * phi(1/t) is strictly convex and
    increasing with lim_{t->0+} L(t) = 0. Midpoint rule <= integral <= trapezoid rule.
    """
    must(type(panels) is int and panels >= 1 and u >= Z0 and a > Z0 and b > Z0, "uniform area domain")
    if u == Z0:
        return Z0, Z0
    an, ad = a.numerator, a.denominator
    bn, bd = b.numerator, b.denominator
    un, ud = u.numerator, u.denominator

    def eval_pt(num_t: int, den_t: int, upper: int) -> int:
        ea = _dexp_neg(an * den_t, ad * num_t)[upper]
        eb = _dexp_neg(bn * den_t, bd * num_t)[upper]
        mass = D - ea - eb
        if mass <= 0:
            raise RecountError("uniform area nonpositive mass")
        return -_dlog(mass, D)[1 - upper]

    low_acc = 0
    high_acc = 0
    two_p = 2 * panels
    for j in range(1, panels + 1):
        m_idx = 2 * j - 1
        low_acc += m_idx * eval_pt(m_idx * un, two_p * ud, 0)
        end_v = j * eval_pt(j * un, panels * ud, 1)
        high_acc += end_v if j == panels else 2 * end_v

    scale = (u * u) * Q(1, 2 * panels * panels * D)
    return low_acc * scale, high_acc * scale


# ---------------------------------------------------------------------------
# Direct Tensor-Product Box Polarized Blossom Helpers (1D, 2D, and 3D)
# ---------------------------------------------------------------------------

def blossom_1d_quad(c0: Q, c1: Q, c2: Q, lo_x: Q, hi_x: Q) -> Q:
    """Maximum of the 3 degree-2 Bernstein/blossom coefficients of c0 + c1*x + c2*x^2 on [lo_x, hi_x]."""
    b00 = c0 + c1 * lo_x + c2 * lo_x * lo_x
    b01 = c0 + c1 * (lo_x + hi_x) * HALF + c2 * lo_x * hi_x
    b11 = c0 + c1 * hi_x + c2 * hi_x * hi_x
    return max(b00, b01, b11)


def _pair_stats(lo_v: Q, hi_v: Q) -> tuple[tuple[Q, Q], tuple[Q, Q], tuple[Q, Q]]:
    """Return (mean, prod) for the 3 degree-2 Bernstein blossom pairs (lo,lo), (lo,hi), (hi,hi)."""
    return (
        (lo_v, lo_v * lo_v),
        ((lo_v + hi_v) * HALF, lo_v * hi_v),
        (hi_v, hi_v * hi_v),
    )


def _polar_prod3(a0: Q, as_: Q, ad: Q, at: Q,
                 b0: Q, bs_: Q, bd: Q, bt: Q,
                 ss: tuple[Q, Q], sd: tuple[Q, Q], st: tuple[Q, Q]) -> Q:
    """Tensor-product box Bernstein polar form (degree (2,2,2)) of two affine forms in (s, d, T).

    On a box [s0,s1] x [d0,d1] x [t0,t1], the tensor-product polar form is multiaffine
    separately in each coordinate pair (s1,s2), (d1,d2), (t1,t2), mapping:
      1 -> 1,  s -> ms,  s^2 -> ps,  s*d -> ms*md,  s*T -> ms*mt,  d*T -> md*mt.
    Hence for f = a0 + as*s + ad*d + at*T and g = b0 + bs*s + bd*d + bt*T:
      B(f*g) = f(ms,md,mt)*g(ms,md,mt) + as*bs*(ps - ms^2) + ad*bd*(pd - md^2) + at*bt*(pt - mt^2).
    These 27 values are identically the 27 tensor-product Bernstein coefficients of f*g on the box.
    """
    ms, ps = ss
    md, pd = sd
    mt, pt = st
    va = a0 + as_ * ms + ad * md + at * mt
    vb = b0 + bs_ * ms + bd * md + bt * mt
    return (
        va * vb
        + as_ * bs_ * (ps - ms * ms)
        + ad * bd * (pd - md * md)
        + at * bt * (pt - mt * mt)
    )


def _self_test_blossom3() -> None:
    """Verify _polar_prod3 matches exact value-to-Bernstein on a non-separable 3D product."""
    # f(s,d,T) = 1 + 2s + 3d - T, g(s,d,T) = -2 + s - 4d + 5T on [1,3] x [-2,2] x [0,4]
    s_rng, d_rng, t_rng = (Q(1), Q(3)), (Q(-2), Q(2)), (Q(0), Q(4))
    ss = _pair_stats(*s_rng)
    sd = _pair_stats(*d_rng)
    st = _pair_stats(*t_rng)
    vals = {}
    for i in range(3):
        sv = s_rng[0] + (s_rng[1] - s_rng[0]) * Q(i, 2)
        for j in range(3):
            dv = d_rng[0] + (d_rng[1] - d_rng[0]) * Q(j, 2)
            for k in range(3):
                tv = t_rng[0] + (t_rng[1] - t_rng[0]) * Q(k, 2)
                vals[(i, j, k)] = (Q(1) + 2 * sv + 3 * dv - tv) * (Q(-2) + sv - 4 * dv + 5 * tv)
    for ax in range(3):
        for key in list(vals):
            if key[ax] == 1:
                k0 = key[:ax] + (0,) + key[ax + 1:]
                k2 = key[:ax] + (2,) + key[ax + 1:]
                vals[key] = 2 * vals[key] - (vals[k0] + vals[k2]) * HALF
    for i in range(3):
        for j in range(3):
            for k in range(3):
                bp = _polar_prod3(Q(1), Q(2), Q(3), Q(-1), Q(-2), Q(1), Q(-4), Q(5), ss[i], sd[j], st[k])
                must(bp == vals[(i, j, k)], "blossom3 self-test mismatch")


# ---------------------------------------------------------------------------
# Strict JSON Loader & Constants Verification
# ---------------------------------------------------------------------------

def _reject_float(tok: str) -> None:
    raise RecountError("nonintegral JSON token: " + tok)


def _no_dups(pairs: list[tuple[str, object]]) -> dict[str, object]:
    d: dict[str, object] = {}
    for k, v in pairs:
        if k in d:
            raise RecountError("duplicate key: " + k)
        d[k] = v
    return d


def load_json(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    try:
        obj = json.loads(raw, parse_float=_reject_float, parse_constant=_reject_float, object_pairs_hook=_no_dups)
    except RecountError:
        raise
    except ValueError as exc:
        raise RecountError("malformed JSON: " + str(exc)) from exc
    must(type(obj) is dict, "root JSON dict")
    return obj, sha


def verify_constants(meta: dict) -> None:
    must(type(meta) is dict and set(meta) == REQ_META_KEYS, "meta keys")
    must(meta["constant"] == "C_89f", "meta constant id")

    # Verify decimal engine cutoff & tightness invariants at D = 10^28 (e > 8/3 => e^-70 < (3/8)^70 < 1/D)
    must(D < (16 ** 26) * 26, "Mercator tightness bound")
    must(D * (3 ** 27) < (10 ** 27) * fact_int(27), "Taylor exp tightness bound")
    must(D * (3 ** 70) < (8 ** 70), "exp cutoff bound")

    G = must_frac(meta["G_num"], meta["G_den"], "meta G")
    base = must_frac(meta["base_num"], meta["base_den"], "meta base")
    must(G > Z0 and base > U1, "G/base positive")

    # Pin headline theorem: C_89f <= G <= 211/100 < log(base) <= log(33/4) < 211381/100000
    must(G <= HEADLINE_G, "G <= 211/100")
    must(base <= HEADLINE_BASE, "base <= 33/4")
    must(G < log_lo(base), "G < log(base)")
    must(log_hi(base) < PRIOR_MAIN_G, "log(base) < 211381/100000")
    must(G < PRIOR_MAIN_G, "beats live main 211381/100000")
    must(base < PRIOR_MAIN_BASE, "base < 207/25")

    # Independent Conlon (2012, Thm 5) 3-color recursion bracket using uniform mesh
    # (see [Sha2026-89f] Part E; Phi_2(h) = 2h + int_0^1 L_{h,h}(u) du is strictly convex).
    lo_b: list[Q] = []
    hi_b: list[Q] = []
    for delta in (-800, 0, 800):
        h = Q(761700 + delta, 1000000)
        al, ah = area_uniform_dec(h, h, U1, 768)
        lo_b.append(2 * h + al)
        hi_b.append(2 * h + ah)
    must(hi_b[1] < min(lo_b[0], lo_b[2], log_lo(Q(8322, 1000))), "Conlon upper")
    must(2 * lo_b[1] - max(hi_b[0], hi_b[2]) > log_hi(Q(8321, 1000)), "Conlon lower")


# ---------------------------------------------------------------------------
# Independent Book Box Verification (Decimal + Uniform Area + 3D Blossom)
# ---------------------------------------------------------------------------

def verify_fee_dec(p: Q, J: int, z: Q, y: Q, a: Q, b: Q, c: Q) -> None:
    """Verify Part D eq (1) strict menu feasibility in decimal 10^28 arithmetic."""
    must(Z0 < p < U1 and Z0 < y < U1 and Z0 < z < U1 and a > Z0 and b > Z0 and c > Z0, "fee domain")
    must(a > -J * log_lo(p) - log_lo(U1 - y) + y * (U1 - z) / z, "active fee")
    q = p + (U1 - p) * z
    div = q * log_hi(q / p) + (U1 - q) * log_hi(U1 - z)
    chg = -log_lo(y) - (U1 - z) * (U1 - y) + J * div
    mu_hi = exp_neg_hi(b) + exp_neg_hi(c)
    must(mu_hi < U1, "alt prob sum")
    must(-log_hi(mu_hi) > chg, "alt fee")


def verify_box_recount(box: dict, meta: dict) -> tuple[int, int, dict]:
    must(type(box) is dict and set(box) == REQ_BOX_KEYS, "box keys")
    SB = must_int(meta["scale_book"], "scale_book")
    must(SB > 0, "scale_book > 0")

    def num(x: object) -> Q:
        return Q(must_int(x, "int field"), SB)

    J = must_int(box["J"], "J int")
    K = must_int(box["K"], "K int")
    must(J >= 1 and K >= 1, "J, K >= 1")
    d_max = must_frac(box["d_max_num"], box["d_max_den"], "box d_max")
    s0 = must_frac(meta["s_lo_num"], meta["s_lo_den"], "meta s_lo")
    s1 = must_frac(meta["f_num"], meta["f_den"], "meta f")
    p0 = must_frac(meta["p0_num"], meta["p0_den"], "meta p0")
    ps = num(box["ps"])
    g0, g1 = num(box["g0"]), num(box["g1"])
    gr0, gr1 = num(box["gr0"]), num(box["gr1"])
    c_val, cg, cq = num(box["c"]), num(box["cg"]), num(box["cq"])
    hg, hb, tail = num(box["hg"]), num(box["hb"]), num(box["residue"])
    must(Z0 < s0 < s1 < U1 and Z0 < d_max < s0 and s1 + d_max <= U1, "box domain")
    must(Z0 < p0 < HALF, "p0 domain")
    y_min = s0 - d_max

    must(hg > Z0 and hb > Z0 and exp_neg_hi(hg) + exp_neg_hi(hb) < U1, "red suffix domain")
    must(area_uniform_dec(hg, hb, U1, 512)[1] <= tail, "red suffix uniform area")

    raw_heat = box["heat"]
    raw_area = box["area"]
    must(type(raw_heat) is list and type(raw_area) is list, "heat/area list")
    n_planes = len(raw_heat)
    must(n_planes >= K and len(raw_area) == n_planes, "planes len")
    heat: list[tuple[Q, Q]] = []
    for r in raw_heat:
        must(type(r) is list and len(r) == 2, "heat pair")
        heat.append((num(r[0]), num(r[1])))
    heights = [num(v) for v in raw_area]
    for i in range(K - 1):
        must(heat[i][0] >= heat[i + 1][0], "slope order")

    for (ap, bp), hcap in zip(heat, heights, strict=True):
        must(ap > Z0 and bp > Z0 and exp_neg_hi(ap) + exp_neg_hi(bp) < U1, "plane domain")
        m_hi = U1 - exp_neg_lo(ap / y_min) - exp_neg_lo(bp / y_min)
        must(m_hi > Z0 and -y_min * log_hi(m_hi) > bp, "alt heat L(y_min) > B")
        must(area_uniform_dec(ap, bp, U1, 512)[1] <= hcap, "plane uniform area")

    raw_cap = box["cap"]
    must(type(raw_cap) is list and len(raw_cap) == 2, "cap pair")
    fees = [num(raw_cap[0]), num(raw_cap[1])]

    raw_win = box["winner"]
    raw_red = box["red"]
    must(type(raw_win) is list and type(raw_red) is list, "schedule lists")
    n_W = len(raw_win)
    n_R = len(raw_red)
    must(n_W >= K and n_W % K == 0 and n_R >= 1, "schedule lengths")
    sb = n_W // K
    fee_ct = 0

    for side in range(2):
        dv = d_max if side == 1 else -d_max
        pv = p0 + ps * dv
        must(Z0 < pv < U1, "p domain")

        run = Z0
        tot_w = Z0
        for j, row in enumerate(raw_win, 1):
            must(type(row) is list and len(row) == 5, "winner row shape")
            zw, yw, bw = num(row[0]), num(row[1 + side]), num(row[3 + side])
            uj = Q(j, n_W)
            run += heat[(j - 1) // sb][0]
            verify_fee_dec(pv, J, zw, yw, (J * run) * Q(1, j), bw, c_val / uj)
            fee_ct += 1
            tot_w += bw * (2 * j - 1)
        mw = tot_w * Q(1, 2 * n_W * n_W)

        tot_r = Z0
        for j, row in enumerate(raw_red, 1):
            must(type(row) is list and len(row) == 5, "red row shape")
            zr, yr, ar = num(row[0]), num(row[1 + side]), num(row[3 + side])
            uj = Q(j, n_R)
            verify_fee_dec(pv, J, zr, yr, ar, cg / uj, cq / uj)
            fee_ct += 1
            tot_r += ar * (2 * j - 1)
        mr = tot_r * Q(1, 2 * n_R * n_R)
        must(mr <= fees[side], "red cap")

        for sv in (s0, s1):
            xv, yv = sv + dv, sv - dv
            gw = g0 + g1 * sv
            bs = [ap * xv + bp * yv + hc - gw for (ap, bp), hc in zip(heat, heights, strict=True)]
            must(min(bs) > Z0, "intercept > 0")
            must(c_val * yv + mw + (J * sum(bs[:K], Z0)) * Q(1, K) < gw, "winner budget")

    # Direct Algebraic 3D Tensor-Product Polarized Blossom for Red completion
    cuts = box["cuts"]
    must(type(cuts) is list and len(cuts) >= 1, "cuts list")
    n_panels = len(cuts)
    T_max = s1 + d_max
    s_stats = _pair_stats(s0, s1)
    d_stats = _pair_stats(-d_max, d_max)
    # Affine interpolation K(d) = k0 + k1 * d of endpoint caps on [-d_max, +d_max]
    k0 = (fees[0] + fees[1]) * HALF
    k1 = (fees[1] - fees[0]) / (2 * d_max)

    b_forms = [
        (hc - g0, ap + bp - g1, ap - bp)
        for (ap, bp), hc in zip(heat, heights, strict=True)
    ]

    blossom_ct = 0
    for panel, cut in enumerate(cuts):
        must(type(cut) is list and len(cut) >= 1, "cut panel list")
        n_cuts = len(cut)
        freq = [0] * (n_planes + 1)
        wt = [0] * (n_planes + 1)
        for m, idx in enumerate(cut):
            must(type(idx) is int and 0 <= idx <= n_planes, "cut idx")
            freq[idx] += 1
            wt[idx] += 2 * m + 1
        coeff = sum((wt[p + 1] * heat[p][0] for p in range(n_planes)), Z0) * Q(1, 2 * n_cuts * n_cuts)
        inv_nc = Q(1, n_cuts)

        f0 = sum((freq[p + 1] * b_forms[p][0] for p in range(n_planes)), Z0) * inv_nc
        fs = sum((freq[p + 1] * b_forms[p][1] for p in range(n_planes)), Z0) * inv_nc
        fd = sum((freq[p + 1] * b_forms[p][2] for p in range(n_planes)), Z0) * inv_nc

        t_lo = T_max * Q(panel, n_panels)
        t_hi = T_max * Q(panel + 1, n_panels)
        t_stats = _pair_stats(t_lo, t_hi)

        for ss in s_stats:
            ms, _ps = ss
            for sd in d_stats:
                md, _pd = sd
                kd_mean = k0 + k1 * md
                for st in t_stats:
                    mt, pt = st
                    term1 = _polar_prod3(cg, cq, -cq, Z0, Z0, Z0, Z0, U1, ss, sd, st)
                    term2 = kd_mean * pt
                    term3 = -J * coeff * pt + J * _polar_prod3(f0, fs, fd, Z0, Z0, Z0, Z0, U1, ss, sd, st)
                    term4 = _polar_prod3(Z0, U1, U1, -U1, hg, hb, -hb, Z0, ss, sd, st)
                    term5 = tail * _polar_prod3(Z0, U1, U1, -U1, Z0, U1, U1, -U1, ss, sd, st)
                    base_b = term1 + term2 + term3 + term4 + term5 - (gr0 + gr1 * ms)
                    must(base_b < Z0, f"3D blossom plane=0 band={box['band']} panel={panel}")
                    blossom_ct += 1
                    for p in range(n_planes):
                        ap = heat[p][0]
                        b0p, bsp, bdp = b_forms[p]
                        extra = _polar_prod3(Z0, U1, U1, -U1, -b0p, -bsp, -bdp, ap, ss, sd, st)
                        must(base_b + extra < Z0, f"3D blossom plane={p+1} band={box['band']} panel={panel}")
                        blossom_ct += 1

    must(blossom_ct > 0 and fee_ct > 0, "non-vacuous box recount")
    return fee_ct, blossom_ct, {
        "g0": g0, "g1": g1, "gr0": gr0, "gr1": gr1,
        "d_max": d_max, "s0": s0, "s1": s1, "p0": p0,
    }


# ---------------------------------------------------------------------------
# Independent Prefix Verification (Chord Majorant + 1D/2D Polarized Blossom)
# ---------------------------------------------------------------------------

def verify_prefix_recount(pref: dict, meta: dict, box_infos: list[dict]) -> tuple[int, Q]:
    must(type(pref) is dict and set(pref) == {"kappa", "rows"}, "prefix keys")
    SR = must_int(meta["scale_rate"], "scale_rate")
    must(SR > 0, "scale_rate > 0")
    G = must_frac(meta["G_num"], meta["G_den"], "meta G")
    L = must_frac(meta["L_num"], meta["L_den"], "meta L")
    SF = must_frac(meta["f_num"], meta["f_den"], "meta f")
    v_lo = must_frac(meta["v_lo_num"], meta["v_lo_den"], "meta v_lo")
    v_hi = must_frac(meta["v_hi_num"], meta["v_hi_den"], "meta v_hi")
    s_lo = must_frac(meta["s_lo_num"], meta["s_lo_den"], "meta s_lo")
    p0 = must_frac(meta["p0_num"], meta["p0_den"], "meta p0")
    must(Z0 < L < U1, "prefix L in (0, 1)")
    must(Z0 <= v_lo < v_hi <= L, "window bounds in [0, L]")
    must(Z0 < s_lo < SF < U1, "s_lo, f in (0, 1)")
    must(Z0 < p0 < HALF, "p0 domain")

    d_nums = meta["d_bounds_num"]
    d_den = must_int(meta["d_bounds_den"], "d_bounds_den")
    n_lam = must_int(meta["n_lam"], "n_lam")
    must(d_den > 0, "d_bounds_den > 0")
    must(type(d_nums) is list and len(d_nums) == 4, "d_bounds_num list")
    for x in d_nums:
        must_int(x, "d_bounds_num int")
    must(d_nums[0] == 0, "d_bounds starts at 0")
    must(1 <= n_lam <= 1024, "n_lam range")
    d_bounds = [Q(x, d_den) for x in d_nums]
    for m in range(3):
        must(d_bounds[m] < d_bounds[m + 1], "d_bounds strictly increasing")
        must(box_infos[m]["d_max"] == d_bounds[m + 1], "d_bounds mismatch with box d_max")
        must(box_infos[m]["s0"] == s_lo and box_infos[m]["s1"] == SF, "box s-range mismatch")
        must(box_infos[m]["p0"] == p0, "box p0 mismatch")
    d3 = d_bounds[3]

    green_dens = U1 - 2 * p0
    must(Z0 < green_dens < U1, "green density domain")
    Q_hi = -log_lo(green_dens)
    must(Q_hi > Z0, "Q_hi positive")

    kappa = Q(must_int(pref["kappa"], "kappa int"), SR)
    must(kappa > Z0 and 2 * exp_neg_hi(kappa) < U1, "kappa domain")
    edge_y = SF - d3
    must(edge_y > Z0 and SF + d3 <= U1, "edge_y range")
    em_hi = U1 - 2 * exp_neg_lo(kappa / edge_y)
    must(em_hi > Z0 and -edge_y * log_hi(em_hi) > kappa, "kappa endpoint slope")
    end_kap = 2 * kappa * SF + area_uniform_dec(kappa, kappa, U1, 512)[1]

    rows = pref["rows"]
    must(type(rows) is list and len(rows) >= 1, "prefix rows list")
    must((L * 1000).denominator == 1 and (v_lo * 1000).denominator == 1 and (v_hi * 1000).denominator == 1, "milli grid")
    L_m = int(L * 1000)
    v_lo_m = int(v_lo * 1000)
    v_hi_m = int(v_hi * 1000)
    cursor = 0
    checks = 0
    worst: Q | None = None

    def chk(val: Q, lbl: str) -> None:
        nonlocal checks, worst
        must(val < G, lbl)
        if worst is None or val > worst:
            worst = val
        checks += 1

    # S(v) = S0 + HALF * v where S0 = 1 - L/2; E(v) = E0 + E1 * v
    S0 = U1 - L * HALF
    S1 = HALF
    E0 = S0 / SF
    E1 = S1 / SF
    req_rkeys = {"a", "b", "inner", "h", "k", "ka", "kb", "ao", "bo"}

    for row in rows:
        must(type(row) is dict and set(row) == req_rkeys, "prefix row keys")
        for rk in req_rkeys:
            must_int(row[rk], "prefix row int")
        ai, bi, inner = row["a"], row["b"], row["inner"]
        must(cursor == ai < bi <= L_m, "prefix coverage")
        must(not (ai < v_lo_m < bi) and not (ai < v_hi_m < bi), "window cuts")
        must(inner in (0, 1), "inner flag")
        if inner == 1:
            must(v_lo_m <= ai and bi <= v_hi_m, "inner inside window")
        else:
            must(bi <= v_lo_m or ai >= v_hi_m, "outer outside window")
        cursor = bi
        a = Q(ai, 1000)
        b = Q(bi, 1000)
        mid = (a + b) * HALF
        h = Q(row["h"], SR)
        must(h > Z0 and 2 * exp_neg_hi(h) < U1, "h domain")

        # INDEPENDENT CHORD MAJORANT for P_h(v) on [a, b] (valid since L_{h,h}(1-t) is convex):
        # int_{1-a}^1 L_h <= area_hi(1) - area_lo(1-a)
        # int_{1-v}^{1-a} L_h(u) du <= (v-a) * [ya + (yb - ya)*(v-a)/(2*(b-a))]
        base_int = area_uniform_dec(h, h, U1, 512)[1] - area_uniform_dec(h, h, U1 - a, 512)[0]
        ya = L_dec_bounds(h, h, U1 - a)[1]
        yb = L_dec_bounds(h, h, U1 - b)[1]
        w_cell = b - a
        q_c2 = (yb - ya) / (2 * w_cell)
        q_c1 = ya - h - 2 * a * q_c2
        q_c0 = h * L + base_int - ya * a + a * a * q_c2

        if inner == 0:
            k = Q(row["k"], SR)
            must(k > Z0 and 2 * exp_neg_hi(k) < U1, "k domain")
            ik = area_uniform_dec(k, k, U1, 512)[1]
            p0_c = q_c0 + 2 * k * S0 + ik
            p1_c = q_c1 + 2 * k * (S1 - S0) - 2 * ik
            p2_c = q_c2 - 2 * k * S1 + ik
            chk(blossom_1d_quad(p0_c, p1_c, p2_c, a, b), f"recount outer [{ai},{bi}]")
        else:
            for vv in (a, b):
                uu = U1 - vv
                must(uu > Z0, "window U > 0")
                ss = S0 + S1 * vv
                ee = ss / SF
                must(s_lo <= ss / uu <= SF, "s/u bounds")
                must(Z0 < ss - d3 * ee and ss + d3 * ee <= U1, "P_other u_end domain")
                must((L - vv) * HALF - d3 * ee > v_hi, "uniqueness")

            # 1. Imbalance ordinary completion via 1D polarized blossom (paired (ka,kb) & (kb,ka))
            ka, kb = Q(row["ka"], SR), Q(row["kb"], SR)
            must(Z0 < ka <= kb and exp_neg_hi(ka) + exp_neg_hi(kb) < U1, "imb (ka,kb)")
            iab = area_uniform_dec(ka, kb, U1, 512)[1]
            Ea = E0 + E1 * a
            must(Ea > Z0 and U1 - b > Z0 and L - a > Z0, "sav3 positivity")
            sav3 = 2 * (U1 - b) * (d3 * Ea) * (d3 * Ea) / (L - a)
            M0 = (ka + kb) * S0 - (kb - ka) * d3 * E0
            M1 = (ka + kb) * S1 - (kb - ka) * d3 * E1
            c0 = q_c0 + M0 + iab - sav3
            c1 = q_c1 + (M1 - M0) - 2 * iab
            c2 = q_c2 - M1 + iab
            chk(blossom_1d_quad(c0, c1, c2, a, b), f"recount imb [{ai},{bi}]")

            # 2. P_other global concave tangent via integral difference area(1)[1] - area(um)[0]
            ao, bo = Q(row["ao"], SR), Q(row["bo"], SR)
            must(ao > Z0 and bo > Z0 and exp_neg_hi(ao) + exp_neg_hi(bo) < U1, "ao, bo")
            um = (S0 + S1 * mid) + d3 * (E0 + E1 * mid)
            must(Z0 < um < U1, "um domain")
            F_um = area_uniform_dec(ao, bo, U1, 512)[1] - area_uniform_dec(ao, bo, um, 512)[0]
            lo_um, hi_um = L_dec_bounds(ao, bo, um)

            def poth_coeffs(d_signed: Q) -> tuple[Q, Q]:
                dj0 = d_signed * E0
                dj1 = d_signed * E1
                p0_v = bo * (L * HALF + dj0) + F_um - lo_um * (S0 + dj0 - um) + (hi_um - lo_um)
                p1_v = ao + bo * (-HALF + dj1) - lo_um * (S1 + dj1)
                return p0_v, p1_v

            # 3. 2D Tensor-Product Polarized Blossom over (v, lam)
            v_stats = _pair_stats(a, b)
            D0 = U1 - E0
            D1 = -U1 - E1

            def max_blossom_2d(A: list[list[Q]], l0: Q, l1: Q) -> Q:
                l_stats = _pair_stats(l0, l1)
                mx: Q | None = None
                for mv, pv in v_stats:
                    vt = (U1, mv, pv)
                    for ml, pl in l_stats:
                        lt = (U1, ml, pl)
                        val = Z0
                        for i in range(3):
                            for j in range(3):
                                if A[i][j] != Z0:
                                    val += A[i][j] * vt[i] * lt[j]
                        if mx is None or val > mx:
                            mx = val
                must(mx is not None, "empty 2d blossom")
                return mx  # type: ignore[return-value]

            W2 = [
                [E0 * E0, 2 * E0 * D0, D0 * D0],
                [2 * E0 * E1, 2 * (E0 * D1 + E1 * D0), 2 * D0 * D1],
                [E1 * E1, 2 * E1 * D1, D1 * D1],
            ]
            WS = [
                [E0 * S0, D0 * S0, Z0],
                [E0 * S1 + E1 * S0, D0 * S1 + D1 * S0, Z0],
                [E1 * S1, D1 * S1, Z0],
            ]
            U2_v = (U1, -2 * U1, U1)

            for m in range(3):
                dm = d_bounds[m]
                dmp = d_bounds[m + 1]
                savm = 2 * (U1 - b) * (dm * Ea) * (dm * Ea) / (L - a)
                bi_m = box_infos[m]
                g0_m, g1_m = bi_m["g0"], bi_m["g1"]
                gr0_m, gr1_m = bi_m["gr0"], bi_m["gr1"]

                A_g = [[Z0, Z0, Z0] for _ in range(3)]
                ph_v = (q_c0 - savm, q_c1, q_c2)
                for i in range(3):
                    A_g[i][0] += ph_v[i] + Q_hi * HALF * U2_v[i]
                    for j in range(3):
                        A_g[i][j] += (g0_m - Q_hi * HALF) * W2[i][j] + g1_m * WS[i][j]

                def build_other_mat(d_signed: Q, c_w2: Q, c_ws: Q) -> list[list[Q]]:
                    po0, po1 = poth_coeffs(d_signed)
                    Sd0 = S0 + d_signed * E0
                    Sd1 = S1 + d_signed * E1
                    R = (D0 * Sd0, D0 * Sd1 + D1 * Sd0, D1 * Sd1)
                    M = [[Z0, Z0, Z0] for _ in range(3)]
                    M[0][0] += po0
                    M[1][0] += po1
                    for i in range(3):
                        M[i][0] += Q_hi * R[i]
                        M[i][1] -= Q_hi * R[i]
                        for j in range(3):
                            M[i][j] += c_w2 * W2[i][j] + c_ws * WS[i][j]
                    return M

                A_bm = build_other_mat(-dmp, g0_m, g1_m)
                A_bp = build_other_mat(dmp, g0_m, g1_m)
                A_rm = build_other_mat(-dmp, gr0_m, gr1_m)
                A_rp = build_other_mat(dmp, gr0_m, gr1_m)

                for ql in range(n_lam):
                    l0 = Q(ql, n_lam)
                    l1 = Q(ql + 1, n_lam)
                    chk(max_blossom_2d(A_g, l0, l1), f"recount green b={m} [{ai},{bi}] l={ql}")
                    chk(max_blossom_2d(A_bm, l0, l1), f"recount blue- b={m} [{ai},{bi}] l={ql}")
                    chk(max_blossom_2d(A_bp, l0, l1), f"recount blue+ b={m} [{ai},{bi}] l={ql}")
                    chk(max_blossom_2d(A_rm, l0, l1), f"recount red- b={m} [{ai},{bi}] l={ql}")
                    chk(max_blossom_2d(A_rp, l0, l1), f"recount red+ b={m} [{ai},{bi}] l={ql}")

            # 4. Ordinary completion at w = E via 1D polarized blossom
            E2 = (E0 * E0, 2 * E0 * E1, E1 * E1)
            eg0 = q_c0 + Q_hi * HALF * (U2_v[0] - E2[0]) + end_kap * E2[0]
            eg1 = q_c1 + Q_hi * HALF * (U2_v[1] - E2[1]) + end_kap * E2[1]
            eg2 = q_c2 + Q_hi * HALF * (U2_v[2] - E2[2]) + end_kap * E2[2]
            chk(blossom_1d_quad(eg0, eg1, eg2, a, b), f"recount end green [{ai},{bi}]")

            for d_signed, tag in ((-d3, "-"), (d3, "+")):
                po0, po1 = poth_coeffs(d_signed)
                Sd0 = S0 + d_signed * E0
                Sd1 = S1 + d_signed * E1
                R0 = D0 * Sd0
                R1 = D0 * Sd1 + D1 * Sd0
                R2 = D1 * Sd1
                eo0 = po0 + Q_hi * R0 + end_kap * E2[0]
                eo1 = po1 + Q_hi * R1 + end_kap * E2[1]
                eo2 = Q_hi * R2 + end_kap * E2[2]
                chk(blossom_1d_quad(eo0, eo1, eo2, a, b), f"recount end other{tag} [{ai},{bi}]")

    must(cursor == L_m, "prefix incomplete")
    must(worst is not None and checks > 0, "non-vacuous prefix recount")
    return checks, worst  # type: ignore[return-value]


def recount_all(data: dict) -> dict:
    _self_test_blossom3()
    must(type(data) is dict and set(data) == {"meta", "prefix", "boxes"}, "top keys")
    meta = data["meta"]
    verify_constants(meta)
    raw_boxes = data["boxes"]
    must(type(raw_boxes) is list and len(raw_boxes) == 3, "3 boxes")
    total_fees = 0
    total_blossoms = 0
    infos: list[dict] = []
    for idx, bx in enumerate(raw_boxes):
        must(type(bx) is dict and bx.get("band") == idx, "band order")
        fc, bc, info = verify_box_recount(bx, meta)
        total_fees += fc
        total_blossoms += bc
        infos.append(info)
    p_chk, worst = verify_prefix_recount(data["prefix"], meta, infos)
    return {
        "G": must_frac(meta["G_num"], meta["G_den"], "meta G"),
        "base": must_frac(meta["base_num"], meta["base_den"], "meta base"),
        "fee_checks": total_fees,
        "blossom3d": total_blossoms,
        "prefix_checks": p_chk,
        "worst_prefix": worst,
    }


def run_recount_negative_controls(base: dict) -> list[tuple[str, str]]:
    def m_g(d: dict) -> None:
        d["meta"]["G_num"] = 21098
        d["meta"]["G_den"] = 10000

    def m_base(d: dict) -> None:
        d["meta"]["base_num"] = 824
        d["meta"]["base_den"] = 100

    def m_g_above(d: dict) -> None:
        d["meta"]["G_num"] = 21101
        d["meta"]["G_den"] = 10000

    def m_milli_trunc(d: dict) -> None:
        d["meta"]["L_num"] = 5201
        d["meta"]["L_den"] = 10000

    def m_inner_flag(d: dict) -> None:
        for r in d["prefix"]["rows"]:
            if r["inner"] == 1:
                r["inner"] = 0
                break

    def m_n_lam_zero(d: dict) -> None:
        d["meta"]["n_lam"] = 0

    def m_d_bounds_mismatch(d: dict) -> None:
        d["meta"]["d_bounds_num"][1] = 18

    def m_empty_cuts(d: dict) -> None:
        d["boxes"][0]["cuts"] = []

    def m_h_bad(d: dict) -> None:
        d["prefix"]["rows"][0]["h"] = 60000  # below log 2

    def m_alt_heat(d: dict) -> None:
        d["boxes"][2]["heat"][15][1] += 2000000000  # breaks L(y_min) > B

    def m_red_fee(d: dict) -> None:
        d["boxes"][0]["red"][100][4] -= 1000000  # breaks Part D active fee

    def m_cuts(d: dict) -> None:
        d["boxes"][1]["cuts"][18] = [0] * len(d["boxes"][1]["cuts"][18])

    cases = [
        ("RNC01_G_below_certified_max", m_g, "recount green"),
        ("RNC02_base_below_exp_G", m_base, "G < log(base)"),
        ("RNC03_G_above_headline", m_g_above, "G <= 211/100"),
        ("RNC04_milli_grid_truncation", m_milli_trunc, "milli grid"),
        ("RNC05_inner_flag_tamper", m_inner_flag, "outer outside window"),
        ("RNC06_n_lam_zero", m_n_lam_zero, "n_lam range"),
        ("RNC07_d_bounds_mismatch", m_d_bounds_mismatch, "d_bounds mismatch"),
        ("RNC08_empty_cuts", m_empty_cuts, "cuts list"),
        ("RNC09_prefix_h_below_log2", m_h_bad, "h domain"),
        ("RNC10_alt_heat_violated", m_alt_heat, "alt heat L(y_min) > B"),
        ("RNC11_red_active_fee_violated", m_red_fee, "active fee"),
        ("RNC12_red_blossom_cuts_zeroed", m_cuts, "3D blossom"),
    ]
    out: list[tuple[str, str]] = []
    for name, fn, expected in cases:
        mut = deepcopy(base)
        fn(mut)
        rejected = False
        why = ""
        try:
            recount_all(mut)
        except RecountError as exc:
            rejected = True
            why = str(exc)
        must(rejected, f"RECOUNT NEGATIVE CONTROL FAILED: {name}")
        must(expected in why, f"RECOUNT NC WRONG REASON ({name}): got {why!r}, expected {expected!r}")
        out.append((name, why))
    return out


def _fmt_ceil_6(x: Q) -> str:
    scaled = ceil_div(x.numerator * 1000000, x.denominator)
    sign = "-" if scaled < 0 else ""
    mag = -scaled if scaled < 0 else scaled
    return f"{sign}{mag // 1000000}.{mag % 1000000:06d}"


def main() -> int:
    here = Path(__file__).resolve().parent
    custom_path = len(sys.argv) > 1
    path = Path(sys.argv[1]) if custom_path else here / "witness_89f.json"
    data, sha = load_json(path)
    if not custom_path:
        must(sha == EXPECTED_WITNESS_SHA256, "default witness SHA-256 mismatch")
    res = recount_all(data)
    ncs = run_recount_negative_controls(data)

    wp_str = _fmt_ceil_6(res["worst_prefix"])
    print("INDEPENDENT DECIMAL/BLOSSOM RECOUNT PASSED (C_89f)")
    print(f"  witness_sha256 : {sha}")
    print(f"  headline_G     : {res['G'].numerator}/{res['G'].denominator} (< log({res['base'].numerator}/{res['base'].denominator}))")
    print(f"  worst_prefix   : <= {wp_str} (rounded up; exact rational strictly < {res['G'].numerator}/{res['G'].denominator})")
    print(f"  prefix_checks  : {res['prefix_checks']} (chord majorant + 1D/2D polarized blossom)")
    print(f"  fee_endpoints  : {res['fee_checks']} (decimal Part D winner + red)")
    print(f"  blossom3d_evals: {res['blossom3d']} (direct 3D tensor-product polarized blossom red completion)")
    print(f"  neg_controls   : {len(ncs)}/{len(ncs)} REJECTED (label-matched)")
    for name, why in ncs:
        print(f"    [REJECTED] {name}: {why}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
