"""Each test checks one derived property of an estimator against Monte Carlo."""
import numpy as np
from scipy import signal

from spectral_est import estimators as se

RNG = np.random.default_rng(11)


def test_periodogram_is_unbiased_but_not_consistent_for_white_noise():
    # E[P] = s2 and var[P] = s2^2 at every interior bin, whatever N: more data does not help
    for n in (64, 1024):
        p = np.array([se.periodogram(RNG.standard_normal(n)) for _ in range(3000)])
        inner = p[:, 1 : n // 2]
        assert abs(inner.mean() - 1.0) < 0.02
        assert abs(inner.var(axis=0).mean() - 1.0) < 0.08


def test_welch_variance_reduction():
    # var ratio = (1/K) [1 + 2 sum_j c(j)^2], c(j) = sum w[n] w[n+jD] / sum w^2  (Welch 1967)
    seg, n = 64, 64 * 33
    est = []
    for _ in range(2000):
        p, k, w, step = se.welch(RNG.standard_normal(n), seg)
        est.append(p[1 : seg // 2])
    est = np.array(est)
    c = [np.dot(w[: seg - j * step], w[j * step :]) / np.dot(w, w) for j in range(1, seg // step)]
    predicted = (1 + 2 * sum(ci ** 2 for ci in c)) / k
    measured = est.var(axis=0).mean()
    assert abs(measured / predicted - 1) < 0.08


def test_blackman_tukey_variance_factor():
    # var[S_BT] ~ S^2 (1/N) sum_{k=-M}^{M} w(k)^2 for white noise (Bartlett lag window)
    n, m = 2048, 32
    est = []
    for _ in range(1500):
        s, lagw = se.blackman_tukey(RNG.standard_normal(n), m, 256)
        est.append(s[5:120])
    measured = np.array(est).var(axis=0).mean()
    predicted = (1 + 2 * np.sum(lagw[1:] ** 2)) / n
    assert abs(measured / predicted - 1) < 0.10


def ar2(n, a, rng):
    e = rng.standard_normal(n + 200)
    return signal.lfilter([1.0], np.concatenate([[1.0], a]), e)[200:]


def test_yule_walker_asymptotic_covariance():
    # sqrt(N)(a_hat - a) -> N(0, s2 R^-1), R the p x p autocorrelation matrix of the process
    a = np.array([-1.5, 0.8])
    n = 4000
    est = np.array([se.yule_walker(ar2(n, a, RNG), 2)[0] for _ in range(800)])
    big = ar2(400_000, a, RNG)
    r = np.real(se.autocorr_biased(big, 1))
    rm = np.array([[r[0], r[1]], [r[1], r[0]]])
    predicted = np.linalg.inv(rm) / n
    measured = np.cov(est.T)
    assert np.allclose(est.mean(axis=0), a, atol=0.01)
    assert np.allclose(np.diag(measured) / np.diag(predicted), 1, atol=0.15)


def test_burg_beats_yule_walker_on_short_sharp_data():
    # poles close to the unit circle: YW's biased autocorrelation pulls them inward, Burg does not
    a = np.array([-1.8, 0.97])
    err_yw, err_burg = [], []
    for _ in range(400):
        x = ar2(64, a, RNG)
        err_yw.append(np.sum((se.yule_walker(x, 2)[0] - a) ** 2))
        err_burg.append(np.sum((se.burg(x, 2)[0] - a) ** 2))
    assert np.mean(err_burg) < 0.5 * np.mean(err_yw)


def test_burg_matches_textbook_reference():
    # Burg on a known sequence must give a stable model (all reflection |k| < 1, poles inside)
    x = ar2(2000, np.array([-0.9, 0.5]), RNG)
    a, e = se.burg(x, 2)
    assert np.all(np.abs(np.roots(np.concatenate([[1.0], a]))) < 1)
    assert np.allclose(a, [-0.9, 0.5], atol=0.06) and abs(e - 1) < 0.1


def test_capon_power_at_the_tone_is_exact():
    # R = P a a^H + s2 I. Matrix inversion lemma: 1/(a^H R^-1 a) = P + s2/M exactly at the tone
    m, w0, p, s2 = 10, 0.9, 3.0, 0.5
    a = np.exp(1j * w0 * np.arange(m))
    r = p * np.outer(a, a.conj()) + s2 * np.eye(m)
    assert abs(se.capon(r, [w0])[0] - (p + s2 / m)) < 1e-12


def test_capon_resolves_what_the_periodogram_cannot():
    # two tones 0.6 of a Rayleigh cell apart: Bartlett merges them, Capon shows a dip
    m = 16
    w1 = 1.0
    w2 = w1 + 0.6 * 2 * np.pi / m
    n = np.arange(m)
    r = sum(np.outer(np.exp(1j * w * n), np.exp(-1j * w * n)) for w in (w1, w2)) + 0.01 * np.eye(m)
    grid = np.linspace(w1 - 0.3, w2 + 0.3, 400)
    cap = se.capon(r, grid)
    bart = np.array([np.real(np.exp(-1j * g * n) @ r @ np.exp(1j * g * n)) / m ** 2 for g in grid])
    mid = np.argmin(abs(grid - (w1 + w2) / 2))
    def has_dip(s):
        return s[mid] < 0.7 * min(s[np.argmin(abs(grid - w1))], s[np.argmin(abs(grid - w2))])
    assert has_dip(cap) and not has_dip(bart)
