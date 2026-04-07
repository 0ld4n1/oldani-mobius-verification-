# Oldani–Möbius Matrix: Numerical Verification

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19319085.svg)](https://doi.org/10.5281/zenodo.19319085)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Verification code for the paper:

> **Gaussian curvature and the distribution of prime gaps: exact identities, adaptive scaling, and spectral analysis**  
> Pedro Luca Oldani — Revised version, April 2026  
> MSC 2020: 11N05 (primary), 11M26, 47B10, 47B35

---

## What this code verifies

All numerical results in **Section 10** of the paper:

| Section | Result | Code function |
|---------|--------|---------------|
| 10.1 / Table 2 | σ²_bulk(X, c) for c = 1, σ = ln X | `table2()` |
| 10.2 / Table 3 | min(3 + L(c, X)) for c ∈ [0.3, 3.0] | `table3()` |
| 10.3 / Table 4 | ‖T_X − M̃_∞‖_HS convergence rate | `table4()` |
| Theorem 3.2 | Exact Frobenius-norm identity (machine precision) | `verify_theorem32()` |
| Lemma 4.6 | Monotonicity F′(σ) ≥ 0.011 for σ ∈ [4, 50] | `verify_monotonicity()` |

---

## Mathematical background

Given the primes p₁ < p₂ < ⋯ ≤ X, we define:

**Gaussian mollifier second derivative:**
$$\varphi''_\sigma(t) = \frac{1}{\sigma^3\sqrt{2\pi}}\left(\frac{t^2}{\sigma^2}-1\right)e^{-t^2/(2\sigma^2)}$$

**Truncated canonical curvature:**
$$C^X_\sigma(t) = -\sum_{p\le X}\varphi''_\sigma(|t|-p)$$

**Oldani–Möbius matrix:**
$$M_X(\sigma)_{ij} = C^X_\sigma(|p_i - p_j|)$$

**Bulk energy (Definition 4.1):**
$$\sigma^2_{\mathrm{bulk}}(X,c) = \frac{\|M_X(\sigma)\|^2_F}{N}, \quad \sigma = c\ln X$$

**Exact identity (Theorem 3.2):**
$$\|M_X(\sigma)\|^2_F = N\cdot C^X_\sigma(0)^2 + 2\sum_d N_d(X)\cdot C^X_\sigma(d)^2$$

where $N_d(X) = \#\{(i,j): i<j,\; p_j-p_i = d\}$.

**Main theorem:** Under adaptive scaling σ = c ln X,  
$$\sigma^2_{\mathrm{bulk}}(X,c) = O(1) \quad \text{as } X\to\infty.$$

---

## Installation

```bash
git clone https://github.com/<user>/oldani-mobius-verification.git
cd oldani-mobius-verification
pip install -r requirements.txt
```

### Requirements

- Python ≥ 3.9
- numpy ≥ 1.24
- scipy ≥ 1.10

**Optional** (much faster prime generation for large X):
```bash
pip install primesieve
```

If `primesieve` is not installed the code falls back to a built-in sieve of Eratosthenes.

---

## Usage

Run the full verification suite (reproduces all tables in Section 10):

```bash
python verify_oldani_mobius.py
```

Expected runtime:
- Up to X = 10 000: ~2 min
- Up to X = 100 000: ~20–40 min (depending on hardware)

### Import as a module

```python
from verify_oldani_mobius import get_primes, sigma_bulk_sq, verify_exact_identity

primes = get_primes(10_000)
sigma, sb2 = sigma_bulk_sq(10_000, c=1.0)
print(f"sigma²_bulk = {sb2:.6f}")

rel = verify_exact_identity(primes, sigma)
print(f"Relative error in Theorem 3.2: {rel:.2e}")
```

---

## Expected output (abbreviated)

```
Theorem 3.2 — Exact Frobenius norm identity verification
X       N    sigma    rel_diff       status
   200     46  5.298  < 1e-14       OK (<1e-13)
   500     95  6.215  < 1e-14       OK (<1e-13)
  1000    168  6.908  < 1e-14       OK (<1e-13)
  ...

Table 2 — sigma²_bulk(X, c=1), sigma = ln X
     X       N    sigma    sigma2_b   sigma2_b*lnX   sigma2_b*ln2X
   100      25    4.605    0.000192       0.000883          0.004068
   500      95    6.215    0.000044       0.000271          0.001686
 1,000     168    6.908    0.000027       0.000190          0.001312
...

Lemma 4.6 — Monotonicity of F(sigma), X = 2000
  min F'(sigma): > 0.011   (paper claims >= 0.011)
  Monotonicity : CONFIRMED
```

---

## File structure

```
oldani-mobius-verification/
├── verify_oldani_mobius.py   # main verification script
├── README.md
├── requirements.txt
├── LICENSE
└── .gitignore
```

---

## Citation

If you use this code, please cite:

```bibtex
@misc{oldani2026gaussian,
  author    = {Oldani, Pedro Luca},
  title     = {Gaussian curvature and the distribution of prime gaps:
               exact identities, adaptive scaling, and spectral analysis},
  year      = {2026},
  month     = {April},
  note      = {Revised version. Computational data and source code
               available at \url{https://doi.org/10.5281/zenodo.19319085}},
  msc       = {11N05, 11M26, 47B10, 47B35}
}
```

---

## License

MIT — see [LICENSE](LICENSE).

---

## Author

**Pedro Luca Oldani**  
Food Engineering, UCEL, Rosario, Argentina.  
This paper was originally written in Spanish and translated into English with the assistance of AI tools.
