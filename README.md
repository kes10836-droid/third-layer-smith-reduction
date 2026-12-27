# Exact Third-Layer Smith Reduction for Resonant Commutators of Structured p-Adic Matrices

**Author:** Oleksandr Kiselov (Independent Researcher, Ukraine)  
**Version:** 1.1.0 (27 December 2026)  
**License:** MIT  
**Status:** Research preprint with reproducible computational audit (not yet peer-reviewed).

## Overview

For each prime $p \ge 5$, this manuscript and reproducibility package analyze a canonical pair of integer matrices $A, B = A^T$ of order $N = p(p+1)$ built from two modular affine digits and a blockwise wrap operation.

Key proved results:
- **Exact word depth (Theorem 3.1):** Every mixed word of length $l$ has exact $p$-adic valuation $k(l) = l - 1 - \lfloor l/(p-1) \rfloor$, with a nonzero scalar multiple of $J_N$ at resonant lengths $m = q(p-1)$.
- **Uniform wrap budget (Theorem 4.3 & Lemma 5.1):** At third normalized precision ($\bmod\ p^3$), at most two wraps survive (plus the step-one nonlinear group correction).
- **All-prime feature saturation (Theorem 5.2):** The feature matrix $\Omega = [U, E_A U, E_B U]$ has exact rank $3(p+2)$ over $\mathbb{F}_p$ for every prime $p \ge 5$ (proved analytically for $p \ge 13$ via $\det M_* = 144 = 2^4 \cdot 3^2$, plus explicit minor certificates for $p = 5, 7, 11$).
- **Compact Smith reduction (Theorem 5.3 & Corollary 5.4):** Exact equivalence over $\mathbb{Z}/p^3\mathbb{Z}$ from $N \times N$ to a unique $3(p+2) \times 3(p+2)$ arrowhead matrix $K$, computable in $O(p^3)$ arithmetic operations and $O(p^2)$ live scalar storage.
- **Double-wrap locality (Theorem 6.4) & dark third-layer witness:** Explicit examples separating $(1, 9, w_D)$ for $w_D \in \{2, 1, 0\}$ at $p = 11, q = 1$, and a dark witness $(0, 0, 12)$ at $p = 7, q = 2$.
- **Exact modular unitary spectrum & process fidelity (Proposition 9.1):** Alongside the $\sqrt{2}$ operator-norm obstruction against interpreting modular depth as physical noise, the Smith triple $(u_D, r_D, w_D)$ determines the exact entanglement fidelity $F_e = p^{-2(3u_D + 2r_D + w_D)}$ and exact cycle/eigenvalue multiplicities of the permutation unitary $U_G |x\rangle = |Gx \bmod p^{t+3}\rangle$ at the matched register modulus $h = t + 3$.

## Contents

- `Kiselov_Third_Layer_Smith_Reduction.pdf` — Compiled 16-page manuscript (v1.1.0).
- `Kiselov_Third_Layer_Smith_Reduction.tex` — Editable LaTeX source (`pdflatex` twice).
- `verify_QRC_M.py` — Compact evaluator and original exact verification.
- `verify_QRC_N.py` — Independent reference audit against `verify_QRC_M.py`.
- `verify_article_examples.py` — Direct dense checks for all five explicit examples in Table 1.
- `verify_unitary_bridge.py` — Exhaustive permutation-register verification of Proposition 9.1 (cycle counts, spectral multiplicities, and relative entanglement fidelity).
- `benchmark_QRC_M.py` — Local CPU benchmark of streamed local-moment transfer and generic vs. arrowhead Smith computation.
- `QRC_N_results.json`, `article_examples_results.json`, `QRC_M_benchmark.json` — Recorded exact outputs and local benchmark JSONs.
- `.github/workflows/ci.yml` — Automated GitHub Actions verification workflow (Python 3.10–3.12).
- `ZENODO_METADATA.md` — Ready-to-use metadata for Zenodo deposit.
- `CITATION.cff`, `LICENSE`, `requirements.txt`, `SHA256SUMS` — Metadata, MIT license, dependencies, and integrity manifest.

## Reproduce

Python 3.10+ (tested on Python 3.10–3.12 with NumPy and SymPy):

```bash
python -m pip install -r requirements.txt
sha256sum -c SHA256SUMS
python verify_article_examples.py
python verify_QRC_N.py
python verify_unitary_bridge.py
python benchmark_QRC_M.py
```

All verification scripts use exact integer/modular arithmetic. Timing numbers from `benchmark_QRC_M.py` depend on local CPU hardware. Finite computational audits complement, rather than replace, the analytic proofs in the manuscript.
