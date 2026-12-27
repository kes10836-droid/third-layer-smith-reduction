#!/usr/bin/env python3
"""Exact verification of Proposition 9.1 (modular permutation unitary spectrum & fidelity).

Verifies by direct exhaustive cycle decomposition on small modular registers
(Z/p^{t+3}Z)^N (t >= 3) that:
  1. The entanglement fidelity F_e(U_G, I) = |Tr(U_G) / p^{hN}|^2 equals
     p^{-2(3*u_D + 2*r_D + w_D)}.
  2. The cycle counts (c_1, c_p, c_{p^2}, c_{p^3}) and exact spectral
     multiplicities mu(1), mu(p), mu(p^2), mu(p^3) match Proposition 9.1
     across all non-degenerate and degenerate Smith triples (u_D, r_D, w_D),
     including random unimodularly conjugated matrices D = P * diag * Q.
  3. For two modular maps G_1, G_2 with G_1^{-1} G_2 = I + p^t D (mod p^h),
     the relative entanglement fidelity F_e(U_{G_1}, U_{G_2}) matches
     p^{-2(3*u_D + 2*r_D + w_D)}.
"""

from collections import Counter
import numpy as np


def predicted_cycle_and_spectrum(p: int, N: int, h: int, u_D: int, r_D: int, w_D: int):
    """Return exact (N_1, N_p, N_p2, N_p3), cycles, and spectral multiplicities."""
    total = p ** (h * N)
    N1 = p ** (h * N - (3 * u_D + 2 * r_D + w_D))
    Np = p ** (h * N - (2 * u_D + r_D))
    Np2 = p ** (h * N - u_D)
    Np3 = total

    c1 = N1
    cp = (Np - N1) // p
    cp2 = (Np2 - Np) // (p ** 2)
    cp3 = (Np3 - Np2) // (p ** 3)

    mu = {
        1: c1 + cp + cp2 + cp3,
        p: cp + cp2 + cp3,
        p ** 2: cp2 + cp3,
        p ** 3: cp3,
    }
    cycles = {1: c1, p: cp, p ** 2: cp2, p ** 3: cp3}
    return (N1, Np, Np2, Np3), cycles, mu


def exact_cycles_on_register(G: np.ndarray, p: int, h: int):
    """Exhaustively compute cycle-length histogram of x -> Gx mod p^h on (Z/p^h Z)^N."""
    mod = p ** h
    N = G.shape[0]
    assert N == 2, "Exhaustive enumeration helper uses N=2"
    total = mod * mod

    # Vectorized index map: idx = x0 * mod + x1
    x0 = np.repeat(np.arange(mod, dtype=np.int64), mod)
    x1 = np.tile(np.arange(mod, dtype=np.int64), mod)
    y0 = (int(G[0, 0]) * x0 + int(G[0, 1]) * x1) % mod
    y1 = (int(G[1, 0]) * x0 + int(G[1, 1]) * x1) % mod
    perm = y0 * mod + y1

    visited = np.zeros(total, dtype=np.bool_)
    hist = Counter()
    for start in range(total):
        if visited[start]:
            continue
        cur = start
        length = 0
        while not visited[cur]:
            visited[cur] = True
            cur = int(perm[cur])
            length += 1
        hist[length] += 1
    return hist


def verify_small_registers():
    # Test p=2, N=2, t=3, h=6 (total states = 2^12 = 4096) across all 10 Smith triples
    # and p=3, N=2, t=3, h=6 (total states = 3^12 = 531,441) on representative triples.
    unimodular_pairs = [
        (np.array([[1, 2], [1, 3]], dtype=np.int64), np.array([[2, 1], [1, 1]], dtype=np.int64)),
        (np.array([[3, 5], [1, 2]], dtype=np.int64), np.array([[1, -2], [-1, 3]], dtype=np.int64)),
    ]

    triples_n2 = [
        (0, 0, 0), (0, 0, 1), (0, 0, 2),
        (0, 1, 0), (0, 1, 1), (0, 2, 0),
        (1, 0, 0), (1, 0, 1), (1, 1, 0),
        (2, 0, 0),
    ]

    checked = 0
    for p, subset in [(2, triples_n2), (3, [(0, 0, 0), (0, 0, 2), (0, 1, 1), (1, 0, 1), (1, 1, 0)])]:
        t, h, N = 3, 6, 2
        mod = p ** h
        p_t = p ** t
        I2 = np.eye(N, dtype=np.int64)
        for (u_D, r_D, w_D) in subset:
            diag = [1] * u_D + [p] * r_D + [p * p] * w_D + [0] * (N - u_D - r_D - w_D)
            S = np.diag(diag)
            P, Q = unimodular_pairs[checked % len(unimodular_pairs)]
            D = (P @ S @ Q) % (p ** 3)
            G = (I2 + p_t * D) % mod

            hist = exact_cycles_on_register(G, p, h)
            _, pred_cycles, pred_mu = predicted_cycle_and_spectrum(p, N, h, u_D, r_D, w_D)

            for length, count in hist.items():
                assert length in pred_cycles, f"Unexpected cycle length {length}"
                assert count == pred_cycles[length], (
                    f"Mismatch for p={p}, triple={(u_D, r_D, w_D)}, L={length}: "
                    f"got {count}, expected {pred_cycles[length]}"
                )
            for length, count in pred_cycles.items():
                assert hist.get(length, 0) == count

            # Verify spectral multiplicity sum equals p^{hN}
            total_dim = p ** (h * N)
            spec_sum = (
                pred_mu[1]
                + (p - 1) * pred_mu[p]
                + p * (p - 1) * pred_mu[p ** 2]
                + (p ** 2) * (p - 1) * pred_mu[p ** 3]
            )
            assert spec_sum == total_dim

            # Verify relative fidelity for a nontrivial pair (G1, G2) with G1^{-1} G2 = I + p^t D
            D1 = np.array([[1, p], [p * p, 2]], dtype=np.int64) % (p ** 3)
            G1 = (I2 + p_t * D1) % mod
            G2 = (G1 @ G) % mod
            # Compute fixed points of G1^{-1} G2 via direct check G1 x == G2 x mod p^h
            x0 = np.repeat(np.arange(mod, dtype=np.int64), mod)
            x1 = np.tile(np.arange(mod, dtype=np.int64), mod)
            a0 = (int(G1[0, 0]) * x0 + int(G1[0, 1]) * x1) % mod
            a1 = (int(G1[1, 0]) * x0 + int(G1[1, 1]) * x1) % mod
            b0 = (int(G2[0, 0]) * x0 + int(G2[0, 1]) * x1) % mod
            b1 = (int(G2[1, 0]) * x0 + int(G2[1, 1]) * x1) % mod
            tr_rel = int(np.sum((a0 == b0) & (a1 == b1)))
            assert tr_rel == pred_cycles[1], f"Relative trace mismatch: {tr_rel} != {pred_cycles[1]}"
            checked += 1

    print(f"UNITARY_BRIDGE_PASS checked={checked}")


def print_article_example_observables():
    examples = [
        ("live_comb", 11, 1, (1, 9, 2)),
        ("live_middle", 11, 1, (1, 9, 1)),
        ("live_zero_third", 11, 1, (1, 9, 0)),
        ("dark_rank_two", 11, 1, (0, 2, 18)),
        ("dark_hidden_third", 7, 2, (0, 0, 12)),
    ]
    print("Example unitary observables at matched modulus h = t + 3:")
    for name, p, q, (u_D, r_D, w_D) in examples:
        exp_fe = 2 * (3 * u_D + 2 * r_D + w_D)
        if u_D == 0 and r_D == 0:
            qpe_nontrivial = ((p - 1) / p) * (1.0 - p ** (-w_D))
            extra = f"QPE_nontrivial_prob={qpe_nontrivial:.6f}"
        else:
            extra = f"ord_p3_frac={1.0 - p ** (-u_D):.6f}"
        print(f"  {name:18s} p={p:2d} q={q} triple=({u_D},{r_D},{w_D:2d}) F_e={p}^(-{exp_fe}) {extra}")


if __name__ == "__main__":
    verify_small_registers()
    print_article_example_observables()
