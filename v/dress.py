# What each voice is made of and wears: the effects, in numpy. Same input, same output. All at 48 kHz, mono in, stereo out.
import numpy as np
from scipy import signal
SR = 48000


def db(x): return 10 ** (x / 20)


def peak(x, f, g, q=1.0):
    A = 10 ** (g / 40); w = 2 * np.pi * f / SR; a = np.sin(w) / (2 * q); c = np.cos(w)
    b = np.array([1 + a * A, -2 * c, 1 - a * A]); d = np.array([1 + a / A, -2 * c, 1 - a / A]); return signal.lfilter(b / d[0], d / d[0], x)


def shelf(x, f, g, high=True, s=.7):
    A = 10 ** (g / 40); w = 2 * np.pi * f / SR; c, sn = np.cos(w), np.sin(w); al = sn / 2 * np.sqrt((A + 1 / A) * (1 / s - 1) + 2); sA = 2 * np.sqrt(A) * al; k = 1 if high else -1
    b = np.array([A * ((A + 1) + k * (A - 1) * c + sA), -2 * k * A * ((A - 1) + k * (A + 1) * c), A * ((A + 1) + k * (A - 1) * c - sA)]); d = np.array([(A + 1) - k * (A - 1) * c + sA, 2 * k * ((A - 1) - k * (A + 1) * c), (A + 1) - k * (A - 1) * c - sA])
    return signal.lfilter(b / d[0], d / d[0], x)


def hp(x, f, n=2): return signal.sosfilt(signal.butter(n, f, 'highpass', fs=SR, output='sos'), x)
def lp(x, f, n=2): return signal.sosfilt(signal.butter(n, f, 'lowpass', fs=SR, output='sos'), x)


def rms(x, gate=.02):
    e = np.abs(x); m = e > e.max() * gate; return np.sqrt(np.mean(x[m] ** 2)) if m.any() else 1e-9


def level(x, target=-20.0): return x * (db(target) / max(rms(x), 1e-9))


def comp(x, thr=-22, ratio=2.5, att=.004, rel=.11):
    e = np.abs(x); a, r = np.exp(-1 / (att * SR)), np.exp(-1 / (rel * SR)); env = np.zeros_like(e); v = 0.0
    for i in range(len(e)):
        k = a if e[i] > v else r; v = k * v + (1 - k) * e[i]; env[i] = v
    L = 20 * np.log10(env + 1e-6); g = np.where(L > thr, -(L - thr) * (1 - 1 / ratio), 0); return x * 10 ** (g / 20)


def room(x, size='wood', wet=-16.0, seed=3):
    """A small wooden room: a few early bounces, then a short dark tail. Stereo."""
    rng = np.random.default_rng(seed); T, pre, fc = dict(shoebox=(.16, .002, 5200), wood=(.24, .004, 4200), headset=(.05, .001, 6000))[size]; n = int(T * 1.6 * SR); out = []
    for ch in (0, 1):
        ir = np.zeros(n + int(pre * SR) + 8); t = np.arange(n) / SR; tail = rng.normal(size=n) * np.exp(-6.9 * t / T) * (1 - np.exp(-t / .006)); ir[int(pre * SR):int(pre * SR) + n] += tail * .5
        for k in range(7): ir[int((pre + .0012 + .0019 * k + rng.random() * .0014) * SR)] += (.75 ** k) * rng.choice([-1, 1]) * .9
        ir = lp(ir, fc); ir /= np.sqrt((ir ** 2).sum()); out.append(signal.fftconvolve(x, ir)[:len(x) + n])
    d = np.pad(x, (0, n)); return np.stack([d + db(wet) * o for o in out], 1)


def pan(x, p):
    """x mono or stereo; p -1..1, a small constant-power move."""
    if x.ndim == 1: x = np.stack([x, x], 1)
    a = (p + 1) * np.pi / 4; return x * np.array([np.cos(a), np.sin(a)]) * np.sqrt(2)


def rustle(dur, seed, gain=-34):
    """A page: short bursts of bright, papery noise."""
    rng = np.random.default_rng(seed); n = int(dur * SR); y = np.zeros(n); t = 0.0
    while t < dur - .04:
        L = int(rng.uniform(.015, .06) * SR); i = int(t * SR); g = signal.sosfilt(signal.butter(2, [2600, 9500], 'band', fs=SR, output='sos'), rng.normal(size=L)) * np.hanning(L) * rng.uniform(.3, 1.0); y[i:i + L] += g[:max(0, n - i)][:L] if i + L <= n else g[:n - i]; t += rng.uniform(.012, .05)
    return y * np.hanning(n) ** .3 * db(gain) * 4


def chirp(seed=1, gain=-20, f=2750):
    """A pea whistle, one short chirp."""
    n = int(.17 * SR); t = np.arange(n) / SR; tr = .5 + .5 * np.sign(np.sin(2 * np.pi * 34 * t + 1)) * np.minimum(1, t / .02); ph = 2 * np.pi * np.cumsum(f * (1 + .035 * np.sin(2 * np.pi * 34 * t)) * (1 + .10 * np.minimum(1, t / .04) - .1)) / SR
    y = (np.sin(ph) + .35 * np.sin(1.012 * ph)) * (.55 + .45 * tr); y += np.random.default_rng(seed).normal(size=n) * .05; e = np.minimum(1, t / .008) * np.minimum(1, (t[-1] - t) / .035); return hp(y * e, 1500) * db(gain)


def crackle(dur, seed, gain=-30):
    rng = np.random.default_rng(seed); n = int(dur * SR); y = np.zeros(n)
    for _ in range(int(dur * 26)):
        i = int(rng.random() * (n - 60)); L = int(rng.uniform(8, 50)); y[i:i + L] += rng.normal(size=L) * np.exp(-np.arange(L) / (L / 4)) * rng.uniform(.2, 1)
    return lp(hp(y, 700), 6500) * db(gain) * 2.2


def gaps(x, floor=.035, min_len=.09):
    """The silent stretches of a line (start, end in samples)."""
    h = int(.008 * SR); e = np.array([np.abs(x[i:i + h]).max() for i in range(0, len(x), h)]); q = e < e.max() * floor; out = []; i = 0
    while i < len(q):
        if q[i]:
            j = i
            while j < len(q) and q[j]: j += 1
            if (j - i) * h / SR >= min_len: out.append((i * h, min(j * h, len(x))))
            i = j
        else: i += 1
    return out


def dress(who, x, seed=1, extras=True):
    """x: mono at 48 kHz -> stereo, dressed. extras: page rustles, the whistle, crackle (they sit only in the gaps)."""
    x = hp(x, 80)
    if who == 'narrator': y = shelf(peak(x, 260, -1.5, 1.0), 4200, 1.5); return pan(level(comp(y), -20), 0)
    if who == 'frank': y = peak(peak(x, 190, 2.0, .9), 3200, 1.0, 1.0); return level(room(level(comp(y, -24, 2.2), -20), 'shoebox', -17, 5), -20)
    if who == 'clause':
        y = lp(peak(peak(x, 230, 2.2, .9), 2600, 1.2, 1.2), 7000, 2); y = room(level(comp(y, -24, 2.2), -20), 'wood', -16, 7)
        if extras:
            z = np.zeros(len(y))
            for k, (a, b) in enumerate(gaps(y.mean(1))[:4]):
                L = min(b - a, int(.22 * SR))
                if L > .07 * SR: z[a:a + L] += rustle(L / SR, seed + k, -36)[:L]
            y = y + z[:, None]
        return level(y, -20)
    if who == 'chatty':
        y = lp(hp(x, 250, 2), 6200, 3); y = np.tanh(level(y, -14) * 2.2) / 2.2; y = peak(peak(y, 1900, 2.5, 1.1), 3600, 1.5, 1.2); d = int(.058 * SR); sl = np.zeros(len(y) + d); sl[d:] = lp(y, 3800) * db(-19); y = np.pad(y, (0, d)) + sl; return level(pan(y, 0), -20)
    if who == 'grock':
        y = lp(hp(x, 105, 2), 8200, 2); y = peak(peak(comp(y, -26, 3.0), 180, 3.6, 1.1), 700, -2.5, .8); y = np.tanh(level(y, -14) * 2.0) / 2.0; d = int(.0031 * SR); z = np.pad(y, (0, d)); z[d:] += y * -.14; y = peak(peak(z, 2600, 4.5, .9), 4300, 3.0, 1.0); y = level(y, -20)
        if extras:
            for k, (a, b) in enumerate(gaps(y)[:4]):
                L = min(b - a, int(.16 * SR))
                if L > .06 * SR: y[a:a + L] += (crackle(L / SR, seed + k, -32) * np.hanning(L)[:int(L / SR * SR)])[:L]
        return level(pan(y, 0), -20)
    if who in ('gem', 'mini'):
        y = lp(hp(x, 190, 2), 9000 if who == 'gem' else 6400, 2); y = peak(peak(y, 1250, 2.2 if who == 'gem' else 3.0, 2.0), 2500, 1.0 if who == 'gem' else -1.0, 1.0); y = np.tanh(level(y, -15) * (1.2 if who == 'gem' else 1.7)) / (1.2 if who == 'gem' else 1.7); y = room(level(y, -20), 'headset', -28 if who == 'gem' else -20, 11)
        return level(pan(y, -.20 if who == 'gem' else .20), -20)
    return pan(level(x, -20), 0)
