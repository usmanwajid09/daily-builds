# Probabilistic PCA

PPCA (Tipping & Bishop) fitted by EM: `x = Wz + μ + ε`, `ε ~ N(0, σ²I)`.
Gives a proper density `p(x) = N(μ, WWᵀ + σ²I)`, posterior latent means,
reconstructions, and a noise-variance estimate — things plain PCA lacks.

- API: `fit`, `transform`, `inverse_transform`, `reconstruct`,
  `score_samples`, `log_likelihood`.
- Run: `python probabilistic_pca/demo.py` · Tests: `pytest tests/test_probabilistic_pca.py`
