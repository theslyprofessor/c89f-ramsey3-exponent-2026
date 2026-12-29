# C_89f (3-Color Ramsey Multiplicity Exponent): Exact Zero-Float Upper Bound `211/100 = 2.11*` (Base `< 33/4 = 8.25`)

**BibTeX key:** `[Tir2026-89f]`
**Author:** Nakul Tiruviluamala ([@theslyprofessor](https://github.com/theslyprofessor)), 29 Dec 2026
**Target constant:** `C_89f` (`constants/89f.md` in `teorth/optimizationproblems`, upstream `493c2489c7ae`)

## Main Result

Let $m_3(n, t)$ be the minimum number of monochromatic $t$-vertex subsets in a $3$-edge-coloring of $K_n$, let $c_t^{(3)} := \lim_{n \to \infty} m_3(n, t) / \binom{n}{t}$, and define the three-color Ramsey multiplicity exponent
$$
C_{89f} := \limsup_{t \to \infty} \frac{-\log c_t^{(3)}}{t^2}
$$
with natural logarithm. We establish an unrefereed, unconditional, exact zero-float certified upper bound:
$$
C_{89f} \le \frac{211}{100} = 2.11 < \log\!\left(\frac{33}{4}\right) = \log(8.25) \approx 2.11021320,
$$
implying $c_t^{(3)} \ge (4/33)^{t^2} = 8.25^{-t^2}$ for all sufficiently large $t$.

- **Prior `main` record `[Sha2026-89f]` (`493c2489c7ae`):** `211381/100000 = 2.11381*` (base `< 207/25 = 8.28`)
- **Conlon (2012, Thm 5) 3-color recursion (`Gamma_3`):** `log(8.321) < Gamma_3 < log(8.322)` (`~2.11881`)
- **This work (`[Tir2026-89f]`):** **`211/100 = 2.11*`** (base `< 33/4 = 8.25`, improvement `-0.00381` below `[Sha2026-89f]`, `+76.3%` deeper gain over Conlon's recursion)

## Proof Overview

See [proof.pdf](proof.pdf) ([proof.tex](proof.tex)) for the complete self-contained mathematical proof, including convexity of $L_{a,b}(u)$, unconditional Phase-2 transfer of Green's prefix imbalance saving, decoupled Book Lemma ceilings $g_{\mathrm{win}}(s)$ and $g_{\mathrm{red}}(s)$ with band-specific Part D score powers $J \in \{5, 6, 9\}$, interior-$d$ interpolation feasibility, exact forced-walk cost $Q(U-w)(S \pm D)$, and full directed-rounding derivations.

Key structural improvements over `[Sha2026-89f]`:
1. **Per-cell asymmetric ordinary prefix predictors `(a_o, b_o)` for non-green outputs (`P_other`)** bounded globally via concave tangent planes of $F(u) = \int_u^1 L_{a_o, b_o}(t)\,dt$.
2. **Decoupled Book ceilings `g_win(s)` vs `g_red(s)` + exact normalized forced-walk cost `Q(U - w)(S +/- D)`**, keeping all stopping offsets $b_i$ and Green/Blue completions on `g_win(s)` while checking Red completion and Red forced-walk branches against `g_red(s)`.
3. **Three-band imbalance partitioning** (`|D|/E` in `[0, 0.017]`, `[0.017, 0.036]`, `[0.036, 0.053]`) with band-specific Part D score powers `J = [5, 6, 9]`, retaining Green's retrospective prefix imbalance saving `2 U D^2 / (L - v)` unconditionally on every Phase 2 branch.
4. **Paired asymmetric imbalance completion `(k_a, k_b)` and `(k_b, k_a)`** (`0 < k_a <= k_b`) outside `|D| <= 0.053 E`, plus per-cell outer rates `k`.
5. **Finer Book discretization** (`L = 0.52`, `f = 0.902`, `p_0 = 0.4519`, `K = 16`, `23` heat planes, `n_W = n_R = 256`, `28` Red panels, asymmetric Red suffix `(h_g, h_b) = (0.700, 0.722)`) and exact degree-(2,2) 2D tensor-product Bernstein certification across `8` forced-walk `lambda`-panels.

## Dual Zero-Shared-Code Pure-Python Verification

Both verifiers use Python 3 (>= 3.10) standard library only, share zero code, contain zero floating-point literals/imports/ops (`0` violations under `ast-zero-float-check.py`), and contain zero raw `assert` or `__debug__` statements (safe under `-B -O -I -S -W error`):

1. **`certify_89f.py`** (primary binary `S = 2^96` engine: 30-term atanh `log`, 24-step backward alternating Horner `exp(-x)`, quadratic quadrature mesh, midpoint concave tangent for `P_h`, 1D/2D/3D value-to-Bernstein conversion):
   - Worst prefix bound: `<= 2.109964 < 211/100`
   - Verified counts: `1,872` prefix checks (1D + 2D), `3,072` Part D fee endpoints, `54,432` 3D Bernstein coefficients
   - Planted-error negative controls: **`17/17` REJECTED** (all label-matched)
   - Apple Silicon single-thread replay: `43.02s` real, `74.1 MiB` peak RSS
2. **`recount_89f_independent.py`** (independent decimal `D = 10^28` engine: pure-integer Newton `isqrt` + alternating Mercator `log`, forward alternating Taylor `exp(-x)`, uniform quadrature mesh, integral-difference + chord majorant for `P_h`, direct algebraic 1D/2D/3D tensor-product box polarized blossoms with 3D self-test):
   - Worst prefix bound: `<= 2.109950 < 211/100`
   - Verified counts: `1,872` prefix checks (1D + 2D), `3,072` Part D fee endpoints, `54,432` 3D blossom evaluations
   - Planted-error negative controls: **`12/12` REJECTED** (all label-matched)
   - Apple Silicon single-thread replay: `71.29s` real, `78.1 MiB` peak RSS

## Reproduction Commands

```bash
# 1. Primary zero-float binary (2^96) verifier (~43s, ~74 MiB RSS, 17/17 negative controls)
python3 -B -O -I -S -W error certify_89f.py

# 2. Independent zero-float decimal (10^28) + polarized-blossom verifier (~71s, ~78 MiB RSS, 12/12 negative controls)
python3 -B -O -I -S -W error recount_89f_independent.py
```

## Artifact SHA-256 Digests

| File | SHA-256 |
| --- | --- |
| `certify_89f.py` | `caab71213fb504c4adb299f957dac7bd28fb2d22a98c1ef5f25d01c01dfb7d95` |
| `recount_89f_independent.py` | `dc6d9bc72f6eda75a117ea0a4e80cf5f544d307877fb9deb1a04f7c8c7c8de5a` |
| `witness_89f.json` | `3775a0334d8af597506dbcf3f142a157f532310f396f39ef483bf424935dfb77` |

## Citation (BibTeX)

```bibtex
@misc{Tir2026-89f,
  author       = {Nakul Tiruviluamala},
  title        = {An Exact Zero-Float Upper Bound $C_{89f} \le 211/100 < \log(33/4)$ for the Three-Color Ramsey Multiplicity Exponent},
  year         = {2026},
  month        = dec,
  note         = {Unrefereed computational certificate and dual zero-float Python verifiers}
}
```
