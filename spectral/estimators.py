"""Classical and parametric spectral estimators, written from the definitions."""
import numpy as np


def periodogram(x, nfft=None):
    n = len(x)
    nfft = nfft or n
    return np.abs(np.fft.fft(x, nfft)) ** 2 / n


def welch(x, seg, overlap=0.5, window="hann", nfft=None):
    """Average of windowed segment periodograms, window normalised to unit power."""
    w = np.hanning(seg + 2)[1:-1] if window == "hann" else np.ones(seg)
    u = np.sum(w ** 2)
    step = int(seg * (1 - overlap))
    starts = range(0, len(x) - seg + 1, step)
    nfft = nfft or seg
    p = [np.abs(np.fft.fft(w * x[s:s + seg], nfft)) ** 2 / u for s in starts]
    return np.mean(p, axis=0), len(p), w, step


def autocorr_biased(x, maxlag):
    n = len(x)
    return np.array([np.dot(x[: n - k], np.conj(x[k:])) / n for k in range(maxlag + 1)])


def blackman_tukey(x, maxlag, nfft):
    """Fourier transform of the lag-windowed biased autocorrelation (Bartlett lag window)."""
    r = autocorr_biased(x, maxlag)
    lagw = 1 - np.arange(maxlag + 1) / (maxlag + 1)
    full = np.zeros(nfft, complex)
    full[: maxlag + 1] = r * lagw
    full[-maxlag:] = np.conj(r[1:] * lagw[1:])[::-1]
    return np.real(np.fft.fft(full)), lagw


def yule_walker(x, p):
    """AR(p): solve R a = -r. Model x[n] = -sum a_k x[n-k] + e[n]."""
    r = np.real(autocorr_biased(x, p))
    rm = np.array([[r[abs(i - j)] for j in range(p)] for i in range(p)])
    a = np.linalg.solve(rm, -r[1:])
    sigma2 = r[0] + np.dot(a, r[1:])
    return a, sigma2


def burg(x, p):
    """Burg's method: each reflection coefficient minimises forward plus backward error power."""
    x = np.asarray(x, float)
    f, b = x.copy(), x.copy()
    a = np.array([1.0])
    e = np.dot(x, x) / len(x)
    for m in range(p):
        fm, bm = f[m + 1:], b[m:-1]
        k = -2.0 * np.dot(fm, bm) / (np.dot(fm, fm) + np.dot(bm, bm))
        a = np.concatenate([a, [0.0]])
        a = a + k * a[::-1]
        f_new = fm + k * bm
        b_new = bm + k * fm
        f[m + 1:], b[m + 1:] = f_new, b_new
        e *= 1 - k * k
    return a[1:], e


def ar_psd(a, sigma2, nfft):
    return sigma2 / np.abs(np.fft.fft(np.concatenate([[1.0], a]), nfft)) ** 2


def capon(r, freqs):
    """Capon (MVDR) spectrum 1 / (a^H R^-1 a) with a = steering vector exp(j w n)."""
    m = r.shape[0]
    ri = np.linalg.inv(r)
    n = np.arange(m)
    out = []
    for w in freqs:
        a = np.exp(1j * w * n)
        out.append(1.0 / np.real(a.conj() @ ri @ a))
    return np.array(out)
