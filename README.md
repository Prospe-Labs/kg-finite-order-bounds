# Bounds for the Grothendieck constants of finite order

**Prospe Labs — version 1, 7 December 2026.** Contact: prospedesk@gmail.com

**Status.** Computer-assisted proofs, produced with AI systems under human direction. The proofs have been
cross-read and the certificates re-run by several independent AI systems (Section 7 of the paper), but **no external
mathematician has refereed them**. Please treat everything here as a claim to be checked; reports of errors are welcome.

The paper is [`article/grothendieck-finite-order-v1.pdf`](article/grothendieck-finite-order-v1.pdf) (21 pages; LaTeX source next to it).

## Results

For the kernel Π₁ − μΠ₃ on the sphere S^{d−1} (the cubic kernel of Bene and Vértesi, arXiv:2609.35399, up to normalisation)
we prove that the hemisphere pair is optimal up to the local threshold μ\*(d) = 2(d+1)(d+3)/((d+4)(3d+7)) for d = 3, …, 12
(their Conjecture 1 in these dimensions), and up to μ = 1/2 in every dimension d ≥ 6. This gives:

| d | K_G(d) ≥ (rounded down) | | d | K_G(d) ≥ (rounded down) |
|---|---|---|---|---|
| 3 | 1.422222 (below the known 1.4406358; not an improvement) | | 9 | 1.640474 |
| 4 | **1.501726** (= 10000/6659, Appendix E); 1.498315 from the kernel | | 10 | 1.652675 |
| 5 | 1.547252 | | 11 | 1.662743 |
| 6 | 1.581281 | | 12 | 1.671191 |
| 7 | 1.606274 | | 24 | 1.682926 |
| 8 | 1.625390 | | 32 | 1.690844 |
| | | | d → ∞ | 6π/11 > 1.713595 (limit of the half-weight bound) |

Closed forms: K_G(d) ≥ 3(d−1)²(d+1)(3d+7) / (4ρ_d² d(d+2)(2d+3)) for 3 ≤ d ≤ 12, and K_G(d) ≥ 12(d²−1)² / (ρ_d² d(11d²+21d+16))
for d ≥ 6, with ρ_d = 2Γ(d/2)/(√π Γ((d−1)/2)). The paper compares each value with the best published lower bound known to us.

Upper bounds (public since 1 December 2026 in [kg-window-bounds](https://github.com/Prospe-Labs/kg-window-bounds), proved again in
Part I of the paper): **K_G(3) ≤ 1.4451349** and **K_G(4) ≤ 1.5192663**. With the lower bound above, 1.501726 < K_G(4) ≤ 1.5192663.

## Files

| path | what |
|---|---|
| `article/` | the paper, PDF and LaTeX |
| `supplement/entradas-CD.json` | exact rational inputs of the certificates of Appendices C and D (Appendix D, *Reading the rational table*, says how to read it) |
| `supplement/caixas-E.json` | the seven starting boxes and all 8851 accepted boxes of the search of Appendix E, with their stored upper bounds |
| `verify/check_rounding.py` | closed forms of Theorems 2 and 3 and the direction of every rounding in the table (Python standard library, exact) |
| `verify/check_boxes_E.py` | independent check of the box certificate of Appendix E: exact cover, replay of the splitting rule, exact check of the tangent boxes, floating-point recomputation of the other boxes (needs numpy) |
| `verify/check_appendix_B.py` | the numerical lemma of Appendix B (d = 3, 4, 5) from the parameters printed in the text, in integer interval arithmetic (needs numpy) |
| `verify/check_tables_CD.py` | reads `entradas-CD.json` and re-runs the certificates of Appendices C and D, in outward-rounded interval arithmetic (needs numpy) |
| `verify/check_leaves_E_exact.py` | recomputes the bound of every box of Appendix E in exact rational arithmetic, as described in the text, and checks the cover (Python standard library) |
| `SHA256SUMS` | checksums of all files |

## How to check this paper

A suggested order, from what takes minutes by hand to what needs a computer. All programs run from the root of this folder,
for example `python3 verify/check_rounding.py`, with Python 3 (tested with 3.13 and 3.14); three of them need numpy (tested with
2.4 and 2.5). Each one takes under a minute on a laptop and prints the numbers that the paper states. They exit with status 0
only if every check passes.

1. **Part I, the window theorem** (Theorem 5, about one page). It turns any explicit mixture of local strategies into an upper
   bound: smooth the tail with Szegő's non-negative kernel, cancel the remaining harmonics with Krivine's construction.
   The numerical inputs and their verifier are in [kg-window-bounds](https://github.com/Prospe-Labs/kg-window-bounds).
2. **Part II, Sections II.1–II.2**: the passage from the kernel to K_G(d) and the reduction (Lemma 4). By hand.
3. **Closed forms and roundings**: `python3 verify/check_rounding.py`. Every lower bound printed in the paper is the exact value
   rounded down.
4. **Theorem 4** (fourth order at the threshold): a by-hand expansion; it explains why nothing small breaks the threshold.
5. **Appendix E** (K_G(4) ≥ 10000/6659, two pages): the reduction, the 32-vertex interpolation lemma and the compact domain
   are by hand. Then `python3 verify/check_boxes_E.py` and `python3 verify/check_leaves_E_exact.py`.
6. **Appendices B, C, D**: the by-hand parts of each appendix, then `verify/check_appendix_B.py` and `verify/check_tables_CD.py`.

Each appendix states which steps are by hand and which are finite computations, and gives enough detail to rewrite its
verifier from the text alone.

## Caveats

- No external mathematician has refereed the proofs. All verifiers were written by AI systems working for the same lab.
- The floating-point part of `check_boxes_E.py` is a check, not a certificate; the certificate is the integer arithmetic of
  Appendix E, re-run in rational arithmetic by `check_leaves_E_exact.py`.
- For d = 3 the lower bound of this paper is below the best known one.

## License

MIT (see `LICENSE`). If you use these results, please cite the paper.
