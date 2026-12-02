# Wool, hair and whiskers: strands gathered in locks along a path, or over a surface.
import numpy as np
from . import sdf as S, bl


def _frame(P):
    T = np.gradient(P, axis=0); T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    u = np.cross(T[0], (0, 0, 1.0)); u = u if np.linalg.norm(u) > .05 else np.cross(T[0], (1.0, 0, 0)); u /= np.linalg.norm(u)
    U = [u]
    for i in range(1, len(P)):
        u = U[-1] - (U[-1] @ T[i]) * T[i]; U.append(u / np.linalg.norm(u))
    U = np.array(U); return T, U, np.cross(T, U)


def along(path, radii, n, locks=14, seed=0, k=14, span=(.45, .9), start=(0.0, .5), tight=.32, wave=.10, freq=5.0, twist=.6, taper=.35, flat=1.0, fill=1.0):
    """Strands that follow a path. radii: the bundle's radius along it. Returns (n, k, 3)."""
    rng = np.random.default_rng(seed)
    P = np.asarray(path, float); tt = np.linspace(0, 1, len(P)); T, U, W = _frame(P)
    rr = np.interp(tt, np.linspace(0, 1, len(radii)), radii)
    la = rng.random(locks) * 2 * np.pi; lr = np.sqrt(rng.random(locks)) * .82 * fill
    lock = rng.integers(0, locks, n)
    ox = lr[lock] * np.cos(la[lock]) + rng.normal(size=n) * tight * .5; oy = lr[lock] * np.sin(la[lock]) + rng.normal(size=n) * tight * .5
    m = np.hypot(ox, oy); cap = np.maximum(m / 1.0, 1); ox, oy = ox / cap, oy / cap
    s0 = start[0] + (start[1] - start[0]) * rng.random(n) ** 1.4; ln = span[0] + (span[1] - span[0]) * rng.random(n)
    out = np.zeros((n, k, 3)); u = np.linspace(0, 1, k)
    ph = rng.random(n) * 6.28 + la[lock]; lk = rng.normal(size=locks) * twist
    for i in range(k):
        t = np.clip(s0 + ln * u[i], 0, 1)
        idx = t * (len(P) - 1); a = np.floor(idx).astype(int); a = np.minimum(a, len(P) - 2); f = (idx - a)[:, None]
        p = P[a] * (1 - f) + P[a + 1] * f; uu = U[a] * (1 - f) + U[a + 1] * f; ww = W[a] * (1 - f) + W[a + 1] * f
        r = np.interp(t, tt, rr)
        c, s = np.cos(lk[lock] * t), np.sin(lk[lock] * t)
        x = (ox * c - oy * s); y = (ox * s + oy * c) * flat
        wv = wave * np.sin(freq * t * 2 * np.pi / 2 + ph) * r
        x = x * r + wv * np.cos(ph); y = y * r + wv * np.sin(ph)
        out[:, i] = p + uu * x[:, None] + ww * y[:, None]
    return out, lock


def on_surface(roots, normals, flow, length, n_per=1, k=8, seed=0, lift=.35, curl=.0, spread=.15, jitter=.25, droop=0.0):
    """Tufts growing from a surface: flow = the direction they lie in."""
    rng = np.random.default_rng(seed); n = len(roots)
    d = normals * lift + flow * (1 - lift) + rng.normal(size=(n, 3)) * spread; d /= np.linalg.norm(d, axis=1, keepdims=True)
    L = length * (1 + rng.normal(size=n) * jitter).clip(.35, 1.8); u = np.linspace(0, 1, k)
    side = np.cross(d, normals); side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-9); up = np.cross(side, d)
    ph = rng.random(n) * 6.28; out = np.zeros((n, k, 3)); p = roots.copy()
    for i in range(k):
        out[:, i] = p
        a = ph + curl * u[i] * 6.28
        dd = d + (side * np.cos(a)[:, None] + up * np.sin(a)[:, None]) * (.9 if curl else 0) + np.array([0, 0, -droop]) * u[i]
        dd /= np.linalg.norm(dd, axis=1, keepdims=True)
        p = p + dd * (L / (k - 1))[:, None]
    return out


def shade(n, dark, light, seed=0, lock=None, spread=.35):
    rng = np.random.default_rng(seed); dark, light = np.array(dark), np.array(light)
    t = rng.random(n) * spread + (1 - spread) * rng.random(64)[(lock if lock is not None else np.zeros(n, int)) % 64]
    return dark + (light - dark) * t[:, None]
