# spectral-estimation

[![checks](https://github.com/VedaMahi321/spectral-estimation/actions/workflows/checks.yml/badge.svg)](https://github.com/VedaMahi321/spectral-estimation/actions/workflows/checks.yml) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25416853.svg)](https://doi.org/10.5281/zenodo.25416853)

How well can you estimate a power spectrum from N samples, and what does each classical method trade away?
Each estimator below is written from its definition (`spectral_est/estimators.py`), and each derived property is checked by Monte Carlo (`tests/`).

Every result is implemented twice, independently, in MATLAB and in Python, and both are checked against the derivation.

- **MATLAB** (base MATLAB, no toolboxes): `cd matlab` then `check_spectral`.
- **Python**: `pip install numpy scipy pytest` then `pytest -q` (about 10 s).


## Install

```
pip install git+https://github.com/VedaMahi321/spectral-estimation
```

Then `import spectral_est`. To run the tests from a clone: `pip install -e .[test]` and `python -m pytest`.

## 1. The periodogram is unbiased for white noise but not consistent

$P(\omega) = \frac{1}{N}\left|\sum_n x[n]e^{-j\omega n}\right|^2$. For white Gaussian noise of variance $\sigma^2$, each interior DFT bin is a complex Gaussian with variance $N\sigma^2$, so $P$ is exponential with mean $\sigma^2$:

$$\mathbb{E}[P(\omega_k)] = \sigma^2, \qquad \operatorname{var}[P(\omega_k)] = \sigma^4 .$$

The variance does not fall with N. More data gives more bins, not better ones.
**Check:** for N = 64 and N = 1024, mean 1.00 and variance 1.00 per bin, within 2 % and 8 %.

## 2. Welch: averaging buys variance with resolution

Split into K segments of length L with hop D, window each, average. For white noise the segment estimates are correlated through the overlap, and Welch (1967) showed

$$\frac{\operatorname{var}[\hat S]}{S^2} = \frac{1}{K}\left[1 + 2\sum_{j\ge1} c(j)^2\right], \qquad c(j) = \frac{\sum_n w[n]\,w[n+jD]}{\sum_n w[n]^2}.$$

With a Hann window and 50 % overlap, $c(1) = 0.177$, so the overlap costs only 6 % against independent segments while nearly doubling K. The price is resolution: about $2\cdot 2\pi/L$ instead of $2\pi/N$.
**Check:** L = 64, K = 65: predicted 0.01635, measured 0.01626.

## 3. Blackman-Tukey: window the autocorrelation instead

$\hat S_{BT}(\omega) = \sum_{|k|\le M} w(k)\,\hat r(k)\,e^{-j\omega k}$. For large N the variance is

$$\operatorname{var}[\hat S_{BT}(\omega)] \approx \frac{S(\omega)^2}{N}\sum_{k=-M}^{M} w(k)^2 ,$$

so a short lag window (small M) trades resolution for variance in the same way as Welch.
**Check:** N = 2048, M = 32, Bartlett lag window: predicted 0.01075, measured 0.01076.

## 4. AR models: Yule-Walker and its asymptotic covariance

For $x[n] = -\sum_{k=1}^{p} a_k x[n-k] + e[n]$, multiplying by $x[n-l]$ and taking expectations gives the Yule-Walker equations $R\,a = -r$.
The estimate is asymptotically normal with

$$\sqrt N(\hat a - a) \to \mathcal N\!\left(0,\ \sigma_e^2 R^{-1}\right).$$

**Check:** AR(2) with $a = [-1.5, 0.8]$, N = 4000: estimates unbiased to 0.01, variance 1.05-1.09 times the asymptotic value (finite N).

## 5. Burg: why it wins on short data with sharp peaks

Yule-Walker uses the biased autocorrelation, which is the true one multiplied by a triangular window; this pulls poles away from the unit circle.
Burg instead picks each reflection coefficient to minimise forward plus backward prediction error,

$$k_m = \frac{-2\sum_n f_{m-1}[n]\,b_{m-1}[n-1]}{\sum_n f_{m-1}[n]^2 + \sum_n b_{m-1}[n-1]^2},$$

which guarantees $|k_m| \le 1$ (Cauchy-Schwarz), so the model is always stable, with no windowing of the data.
**Check:** poles at radius 0.985, only 64 samples: Burg's coefficient error is 0.0039 against Yule-Walker's 0.094, 24 times smaller.

## 6. Capon (MVDR): a data-adaptive filter per frequency

Choose a filter $h$ that passes $e^{j\omega n}$ with unit gain and minimises output power: $\min h^H R h$ subject to $h^H a(\omega) = 1$.
Lagrange multipliers give $h = R^{-1}a / (a^H R^{-1}a)$ and output power

$$P_{Capon}(\omega) = \frac{1}{a(\omega)^H R^{-1} a(\omega)} .$$

For one tone, $R = P\,aa^H + \sigma^2 I$, and the matrix inversion lemma gives exactly $P_{Capon}(\omega_0) = P + \sigma^2/M$.
**Check:** exact to 1e-12; and two tones 0.6 of a Rayleigh cell apart show a dip with Capon but merge in the Bartlett (periodogram) spectrum.

## References

- P. Stoica and R. Moses, *Spectral Analysis of Signals*, Prentice Hall, 2005.
- P. D. Welch, "The use of fast Fourier transform for the estimation of power spectra," IEEE Trans. Audio Electroacoust., 1967.
- S. M. Kay, *Modern Spectral Estimation: Theory and Application*, 1988.
- J. Capon, "High-resolution frequency-wavenumber spectrum analysis," Proc. IEEE, 1969.

MIT licence.
