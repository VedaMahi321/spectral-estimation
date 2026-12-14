function check_spectral()
% Spectral estimators from their definitions, each derived property checked by Monte Carlo. Base MATLAB only.
rng(11);

% 1. periodogram: unbiased for white noise, variance s2^2 whatever N
for N = [64 1024]
    P = abs(fft(randn(N, 3000))).^2 / N;
    inner = P(2:N/2, :);
    fprintf('periodogram N=%4d: mean %.3f  var %.3f  (theory 1, 1)\n', N, mean(inner(:)), mean(var(inner, 0, 2)));
    assert(abs(mean(inner(:)) - 1) < 0.02 && abs(mean(var(inner, 0, 2)) - 1) < 0.08);
end

% 2. Welch: var ratio = (1/K)[1 + 2 sum c(j)^2]
L = 64; D = L/2; N = L * 33;
w = hann_periodic_inner(L);
est = zeros(L/2 - 1, 2000);
for t = 1:2000
    [p, K] = welch(randn(N, 1), w, D);
    est(:, t) = p(2:L/2);
end
c1 = sum(w(1:L-D) .* w(1+D:L)) / sum(w.^2);
pred = (1 + 2 * c1^2) / K; meas = mean(var(est, 0, 2));
fprintf('Welch K=%d: predicted %.5f  measured %.5f\n', K, pred, meas);
assert(abs(meas / pred - 1) < 0.08);

% 3. Blackman-Tukey with a Bartlett lag window
N = 2048; M = 32; nfft = 256; lagw = 1 - (0:M)' / (M + 1);
est = zeros(115, 1500);
for t = 1:1500
    r = autocorr_biased(randn(N, 1), M) .* lagw;
    full = zeros(nfft, 1); full(1:M+1) = r; full(end-M+1:end) = flipud(r(2:end));
    s = real(fft(full)); est(:, t) = s(6:120);
end
pred = (1 + 2 * sum(lagw(2:end).^2)) / N; meas = mean(var(est, 0, 2));
fprintf('Blackman-Tukey: predicted %.5f  measured %.5f\n', pred, meas);
assert(abs(meas / pred - 1) < 0.10);

% 4. Yule-Walker asymptotic covariance s2 R^-1 / N
a = [-1.5; 0.8]; N = 4000;
est = zeros(800, 2);
for t = 1:800, est(t, :) = yule_walker(ar(N, a), 2)'; end
r = autocorr_biased(ar(4e5, a), 1);
pred = diag(inv([r(1) r(2); r(2) r(1)])) / N; meas = var(est)';
fprintf('Yule-Walker: mean [%.3f %.3f]  var/predicted [%.2f %.2f]\n', mean(est), meas ./ pred);
assert(all(abs(mean(est)' - a) < 0.01) && all(abs(meas ./ pred - 1) < 0.15));

% 5. Burg vs Yule-Walker on short data with poles near the unit circle
a = [-1.8; 0.97]; eyw = zeros(400, 1); eb = zeros(400, 1);
for t = 1:400
    x = ar(64, a);
    eyw(t) = sum((yule_walker(x, 2) - a).^2);
    eb(t) = sum((burg(x, 2) - a).^2);
end
fprintf('short sharp AR(2): Yule-Walker MSE %.4f  Burg MSE %.4f\n', mean(eyw), mean(eb));
assert(mean(eb) < 0.5 * mean(eyw));

% 6. Capon power at a tone is exactly P + s2/M
M = 10; w0 = 0.9; P = 3; s2 = 0.5; av = exp(1j * w0 * (0:M-1)');
R = P * (av * av') + s2 * eye(M);
pc = 1 / real(av' / R * av);
fprintf('Capon at the tone: %.12f  theory %.12f\n', pc, P + s2 / M);
assert(abs(pc - (P + s2 / M)) < 1e-12);
fprintf('All spectral checks passed.\n');
end

function w = hann_periodic_inner(L)
w = 0.5 - 0.5 * cos(2 * pi * (1:L)' / (L + 1));     % same as numpy hanning(L+2)[1:-1]
end

function [p, K] = welch(x, w, D)
L = numel(w); starts = 1:D:numel(x) - L + 1; K = numel(starts); u = sum(w.^2);
p = zeros(L, 1);
for s = starts, p = p + abs(fft(w .* x(s:s+L-1))).^2 / u; end
p = p / K;
end

function r = autocorr_biased(x, maxlag)
N = numel(x); r = zeros(maxlag + 1, 1);
for k = 0:maxlag, r(k + 1) = x(1:N-k)' * x(1+k:N) / N; end
end

function x = ar(N, a)
x = filter(1, [1; a], randn(N + 200, 1)); x = x(201:end);
end

function a = yule_walker(x, p)
r = autocorr_biased(x, p);
a = -toeplitz(r(1:p)) \ r(2:p+1);
end

function a = burg(x, p)
f = x; b = x; a = 1;
for m = 1:p
    fm = f(m+1:end); bm = b(m:end-1);
    k = -2 * (fm' * bm) / (fm' * fm + bm' * bm);
    a = [a; 0] + k * flipud([a; 0]); %#ok<AGROW>
    f(m+1:end) = fm + k * bm; b(m+1:end) = bm + k * fm;
end
a = a(2:end);
end
