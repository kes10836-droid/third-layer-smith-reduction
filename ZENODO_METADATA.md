# Zenodo Deposit Metadata (v1.1.0)

- **Resource type:** Publication -> Preprint (or Software + Preprint bundle)
- **Title:** Exact Third-Layer Smith Reduction for Resonant Commutators of Structured p-Adic Matrices
- **Version:** `1.1.0`
- **Publication date:** `2026-12-27`
- **Author:** Kiselov, Oleksandr (`Independent Researcher, Ukraine`, `kes10836@gmail.com`)
- **License:** MIT License (code & archive) / CC-BY-4.0 (manuscript PDF if preferred on Zenodo)
- **Keywords:**
  - Smith normal form
  - local rings
  - p-adic matrices
  - cyclotomic lattices
  - resonant commutators
  - structured matrices
  - modular permutation unitaries
  - entanglement fidelity

## Abstract / Description (ready to paste)

For each prime $p \ge 5$, we study a canonical pair of integer matrices $A, B = A^T$ of order $N = p(p+1)$, constructed from two modular affine digits and a blockwise wrap operation. Every mixed word of length $l$ has exact $p$-adic valuation $k(l) = l - 1 - \lfloor l/(p-1) \rfloor$; at lengths $m = q(p-1)$ its normalized leading matrix is a nonzero scalar multiple of the all-ones matrix. We derive a uniform bound on surviving wraps and retain the nonlinear group correction required at third precision when the group step is one.

Our main result is the saturation, for every $p \ge 5$, of a three-family feature matrix $\Omega = [U, E_A U, E_B U]$ of width $3(p+2)$, proved analytically for $p \ge 13$ via centered second differences and a $12 \times 12$ boundary integer matrix of determinant $144 = 2^4 \cdot 3^2$ together with explicit minor certificates for $p = 5, 7, 11$. Consequently, the third-precision normalized Smith form of a homogeneous resonant Lie polynomial, or its corresponding product of group commutators, equals that of a $3(p+2)$-square arrowhead matrix with appended zeros. We prove a termwise locality law for double wraps on a positive-degree polynomial flag and exhibit explicit counterexamples showing that the third layer is not determined by the first two, including a dark third-layer witness $(0, 0, 12)$ at $p = 7, q = 2$.

At the matched register modulus $p^{t+3}$ ($t \ge 3$), Proposition 9.1 translates the three Smith multiplicities $(u_D, r_D, w_D)$ into exact spectral multiplicities and exact entanglement (process) fidelity $F_e = p^{-2(3u_D + 2r_D + w_D)}$ of the corresponding modular permutation unitary, while explicitly preserving the $\sqrt{2}$ complex operator-norm obstruction and without claiming quantum hardware speedup. Local moments are computable in $O(p^3)$ arithmetic operations and $O(p^2)$ live scalar storage.

This deposit contains the compiled manuscript PDF (`Kiselov_Third_Layer_Smith_Reduction.pdf`), editable LaTeX source, independent exact verification scripts (`verify_QRC_M.py`, `verify_QRC_N.py`, `verify_article_examples.py`, `verify_unitary_bridge.py`), recorded outputs, GitHub Actions CI workflow, and a SHA256 integrity manifest.
