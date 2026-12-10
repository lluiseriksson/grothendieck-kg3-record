# Certified $\mathbb{Q}(\sqrt{5})$ World Record for the 3D Grothendieck Constant $K_G(3)$ and Two-Qubit Werner Visibility $v_W(2)$

[![CI Verification](https://github.com/lluiseriksson/grothendieck-kg3-record/actions/workflows/ci.yml/badge.svg)](https://github.com/lluiseriksson/grothendieck-kg3-record/actions/workflows/ci.yml)

## Main Certified Result

We establish a rigorous, **100% zero-float**, exact-$\mathbb{Q}(\sqrt{5})$ certified upper bound on the three-dimensional real Grothendieck constant $K_G(3)$ and the corresponding lower bound on the critical local hidden-variable (LHV) visibility threshold $v_W(2) = 1/K_G(3)$ for two-qubit Werner states under arbitrary projective measurements:

$$K_G(3) \;\le\; \mathbf{1.450850367789} \;<\; 1.450851, \qquad v_W(2) \;=\; \frac{1}{K_G(3)} \;\ge\; \mathbf{0.689250953923} \;>\; 0.689250.$$

| Milestone | Upper Bound $K_G(3)$ | Lower Bound $v_W(2)$ | Gap Remaining above $1.4367$ |
| :--- | :---: | :---: | :---: |
| Acín–Gisin–Toner (2006) | `1.5163` | `0.6595` | `0.0796` |
| Hirsch et al. (2017) | `1.4644` | `0.6829` | `0.0277` |
| Designolle et al. (2023) | `1.4546` | `0.6875` | `0.0179` |
| Pullagurla (Dec 2026) | `1.453435412225` | `0.688025045561` | `0.016735` |
| **This Work ($f=12$ exact $\mathbb{Q}(\sqrt{5})$)** | **`1.450850367789`** | **`0.689250953923`** | **`0.014150` (−15.45% closed)** |

## Two-Layer Independent Verification

1. **Layer 1 — Pure-`Init` Lean 4.36.0 (`lean/GrothendieckKG3.lean`, `lean/AuditAxioms.lean`):**
   - 38 audited theorems with **zero `Mathlib`**, **zero `sorryAx`**, **zero `ofReduceBool`** (no `native_decide`), and **zero `trustCompiler`**.
   - Formalizes the ring $\mathbb{Z}[\sqrt{5}]$, exact 17-digit enclosure of $\sqrt{5}$, universal symbolic involutivity and Euclidean isometry of Coxeter $H_3 = I_h$ Householder reflections over $\mathbb{Z}[\sqrt{5}]^3$, convex sign decomposition, rank-1 delocalized local-polytope absorption, local noise absorption, cone-inradius membership, Werner visibility duality, and strict rational dominance over all prior records.
2. **Layer 2 — Strict Zero-Float Exact-$\mathbb{Q}(\sqrt{5})$ Verifier (`verify_m16_zero_float.py`):**
   - Passes strict AST audit `AST_AUDIT = (0, 0, [])` (zero `float` literals, zero `float()` calls, zero `math`/`numpy`/`scipy`/`decimal` imports).
   - Independently verifies the `2.17 MB` certificate `certificates/cert_q5_f12_6918.json.gz` (SHA-256: `0fb3c2679da70984661caf28b1f2928a27bdce668cd3eeb8f3ddb02dca9dd7a6`) in ~40 seconds:
     - Exact orthogonality of all 120 Coxeter $H_3 = I_h$ matrices in $\mathbb{Q}(\sqrt{5})^{3\times 3}$;
     - All $N = 1,442$ vertices ($n = 721$ antipodal pairs) satisfy $\|x_i\|_2^2 \le 1$;
     - Closed oriented convex boundary ($V = 1,442$, $E = 4,320$, $F = 2,880$, $\chi = 2$, $30$ facet orbits) certified without `ConvexHull` with $r_{\mathrm{in}}(P)^2 \ge 498278591 / 500000000 = 0.996557182$;
     - Exact $I_{60}$-averaged LHV model ($5,486$ atoms, integer weights summing to $10^{12}$, $K = 4,495$ orbits) via exact 40-bitplane XOR/`bit_count()` arithmetic;
     - Exact delocalized spectral absorption ($R = 721$ rank-1 terms via exact integer Kronecker multiplication): $\varepsilon_{\mathrm{spec}} = 0.000238124$ (**65.87× tighter** than the nuclear norm $\|E\|_* = 0.015685$), $\varepsilon_{\mathrm{rem}} = 0.000004609$, $\varepsilon_{\mathrm{exact}} = 0.000242733$.

## Reproduction

```bash
# Layer 2: AST audit + full zero-float Q(sqrt(5)) certificate verification (~40s)
pytest -v test_m16_cert.py

# Layer 1: Pure-Init Lean 4.36.0 compilation and axiom audit (~5s)
cd lean
lean -o GrothendieckKG3.olean GrothendieckKG3.lean
LEAN_PATH=. lean AuditAxioms.lean
```

## Figures

![Inradius Optimization and BPCG Convergence](figures/fig1_geometry_bpcg.png)
![Historical K_G(3) and Werner Visibility Record](figures/fig2_kg3_werner_record.png)

## License

MIT License (see `LICENSE`).
