# Clothes: sleeves and trousers as limbs, jackets over a body, flat panels that follow a surface, stitches, buttons.
import numpy as np
from . import sdf as S
from .sdf import F, v3, norm


class Limb:
    """A soft tube along a path. f = its distance, uv(P) = (round, along) in length units, s/angle for folds."""

    def __init__(self, pts, radii, smooth=8, k=0.04):
        P = np.asarray(pts, float); R = np.asarray(radii, float)
        if smooth:
            C = S.catmull(np.column_stack([P, R]), smooth); P, R = C[:, :3], C[:, 3]
        self.P, self.R = P, R
        self.L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        self.f = S.tube(P, R, k=k)
        T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
        u = np.cross(T[0], (0, 0, 1.0)); u = u if np.linalg.norm(u) > .05 else np.cross(T[0], (1.0, 0, 0)); u /= np.linalg.norm(u)
        U = [u]
        for i in range(1, len(P)):
            u = U[-1] - (U[-1] @ T[i]) * T[i]; U.append(u / np.linalg.norm(u))
        self.T, self.U = T, np.array(U); self.W = np.cross(T, self.U)

    def param(self, Q):
        """closest place on the path: s (length), angle, and the local radius"""
        best = np.full(len(Q), 1e9); s = np.zeros(len(Q)); ang = np.zeros(len(Q)); rad = np.zeros(len(Q))
        for i in range(len(self.P) - 1):
            a, b = self.P[i], self.P[i + 1]; ab = b - a; L2 = ab @ ab
            t = np.clip(((Q - a) @ ab) / L2, 0, 1)
            c = a + t[:, None] * ab; d = Q - c; dd = np.einsum('ij,ij->i', d, d)
            m = dd < best
            if m.any():
                best[m] = dd[m]; s[m] = self.L[i] + t[m] * np.sqrt(L2)
                U = self.U[i] + (self.U[i + 1] - self.U[i]) * t[m][:, None]; W = self.W[i] + (self.W[i + 1] - self.W[i]) * t[m][:, None]
                ang[m] = np.arctan2((d[m] * W).sum(1), (d[m] * U).sum(1)); rad[m] = self.R[i] + (self.R[i + 1] - self.R[i]) * t[m]
        return s, ang, rad

    def uv(self, Q, N=None):
        s, a, r = self.param(Q)
        return np.stack([a * float(self.R.mean()), s], 1)

    def at(self, s):
        i = int(np.clip(np.searchsorted(self.L, s) - 1, 0, len(self.P) - 2)); t = (s - self.L[i]) / (self.L[i + 1] - self.L[i])
        return self.P[i] + (self.P[i + 1] - self.P[i]) * t


def elbow_folds(limb, s0, inner, amp=.03, width=.22, n=5, seed=0):
    """Squashed cloth on the inside of a bend, stretched on the outside."""
    def f(P, N):
        s, a, r = limb.param(P)
        ia = np.arctan2(limb.W[np.searchsorted(limb.L, s0)] @ inner, limb.U[np.searchsorted(limb.L, s0)] @ inner)
        side = .5 + .5 * np.cos(a - ia)
        wob = S.vnoise(np.stack([a * 1.3, s * 2, np.full(len(s), seed * 1.0)], 1), seed) * .10
        x = (s - s0 + wob + .10 * np.sin(a - ia)) / width
        env = np.exp(-x * x)
        ridge = np.abs(np.sin(x * n * 1.4 + S.vnoise(P * 3, seed + 3) * 1.2)) ** .7 - .6
        return amp * env * ridge * (.25 + .75 * side)
    return f


def soft_folds(limb, amp=.015, freq=7.0, seed=0, dirn=.8):
    def f(P, N):
        s, a, r = limb.param(P)
        q = np.stack([a * .9, s * 1.6 + dirn * a * .5, np.full(len(s), seed * 3.1)], 1)
        n = S.fbm(q * 1.6, 3, seed)
        return amp * (1 - np.abs(n) * 2.4)
    return f


def evalf(fn, P):
    return fn(np.asarray(P, F))


def conform(fn, poly, dirn=(0, 1, 0), start=-4.0, offset=0.0, thick=.03, h=.02, up=(0, 0, 1), edge=.35, swell=0.0):
    """A flat panel (outline in x,z as seen from the front) laid on the surface fn, travelling along dirn from y=start.
    Returns V, Q, the per-vertex edge distance, and a function that drops any (x,z) onto the surface."""
    poly = np.asarray(poly, float)
    lo, hi = poly.min(0) - h, poly.max(0) + h
    nx = int(np.ceil((hi[0] - lo[0]) / h)) + 1; nz = int(np.ceil((hi[1] - lo[1]) / h)) + 1
    X, Z = np.meshgrid(lo[0] + h * np.arange(nx), lo[1] + h * np.arange(nz), indexing='ij')
    pts = np.stack([X.ravel(), Z.ravel()], 1)
    sd = polydist(pts, poly)                                             # <0 inside
    # pull the cells near the edge onto the outline, so the panel's rim is clean
    near = np.abs(sd) < h * 0.9
    g = np.stack([polydist(pts + [1e-3, 0], poly) - polydist(pts - [1e-3, 0], poly), polydist(pts + [0, 1e-3], poly) - polydist(pts - [0, 1e-3], poly)], 1) / 2e-3
    pts2 = pts.copy(); pts2[near] -= g[near] * sd[near][:, None]
    sd2 = polydist(pts2, poly)
    inside = sd2 < 1e-4

    def drop(xz):
        xz = np.asarray(xz, float)
        p = np.stack([xz[:, 0], np.full(len(xz), start), xz[:, 1]], 1).astype(F)
        d0 = np.asarray(dirn, F)
        for _ in range(60):
            d = fn(p); p = p + d0 * (d * F(.75))[:, None]
        n = S.grad(fn, p, .01)
        return p, n
    P, N = drop(pts2)
    ed = np.clip(-sd2 / max(thick * 1.2, 1e-6), 0, 1)
    rnd = np.sqrt(np.clip(1 - (1 - ed) ** 2, 0, 1))                      # rounded rim
    T = thick * (edge + (1 - edge) * rnd)
    sw = swell * np.clip(-sd2 / .12, 0, 1)
    top = P + N * (offset + T + sw)[:, None].astype(F); bot = P + N * F(offset - thick * .6)
    idx = np.arange(nx * nz).reshape(nx, nz)
    q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
    missed = np.abs(evalf(fn, P)) > .02                                 # points that slid past the edge of the body
    inside = inside & ~missed
    q = q[inside[q].all(1)]
    n = nx * nz
    # rim: edges used once
    e = np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]])
    key = np.sort(e, 1); u, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    rim = e[cnt[inv.ravel()] == 1]
    sides = np.stack([rim[:, 1], rim[:, 0], rim[:, 0] + n, rim[:, 1] + n], 1)
    V = np.concatenate([top, bot]); Q = np.concatenate([q, q[:, ::-1] + n, sides])
    used = np.unique(Q); remap = np.full(len(V), -1); remap[used] = np.arange(len(used))
    xz = np.concatenate([pts2, pts2])
    return V[used], remap[Q], xz[used], drop


def polydist(p, poly):
    """Signed distance to a closed outline (negative inside)."""
    n = len(poly); d = np.full(len(p), 1e9); s = np.ones(len(p))
    j = n - 1
    for i in range(n):
        e = poly[j] - poly[i]; w = p - poly[i]
        b = w - e * np.clip((w @ e) / max(e @ e, 1e-12), 0, 1)[:, None]
        d = np.minimum(d, (b * b).sum(1))
        c1 = p[:, 1] >= poly[i][1]; c2 = p[:, 1] < poly[j][1]; c3 = e[0] * w[:, 1] > e[1] * w[:, 0]
        flip = (c1 & c2 & c3) | (~c1 & ~c2 & ~c3)
        s[flip] *= -1; j = i
    return s * np.sqrt(d)


def smooth_poly(pts, n=8, closed=True):
    P = np.asarray(pts, float)
    if closed:
        Q = np.vstack([P[-1], P, P[0], P[1]]); out = []
        for i in range(1, len(Q) - 2):
            t = np.linspace(0, 1, n, endpoint=False)[:, None]; a, b, c, d = Q[i - 1], Q[i], Q[i + 1], Q[i + 2]
            out.append(.5 * ((2 * b) + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (-a + 3 * b - 3 * c + d) * t ** 3))
        return np.vstack(out)
    return S.catmull(P, n)


def stitches(path, normals, length=.05, gap=.035, rad=.008, lift=.004, seed=0, wob=.12):
    """Hand stitches along a surface path: a list of (p0, pm, p1) little arcs."""
    P = np.asarray(path, float); N = np.asarray(normals, float)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); rng = np.random.default_rng(seed)
    out = []; s = gap
    while s + length < L[-1]:
        l = length * (1 + rng.normal() * wob)
        a = np.array([np.interp(s, L, P[:, k]) for k in range(3)]); b = np.array([np.interp(s + l, L, P[:, k]) for k in range(3)])
        m = np.array([np.interp(s + l / 2, L, P[:, k]) for k in range(3)]); n = np.array([np.interp(s + l / 2, L, N[:, k]) for k in range(3)]); n /= np.linalg.norm(n)
        side = np.cross(b - a, n); side /= max(np.linalg.norm(side), 1e-9)
        j = side * rng.normal() * rad * .8
        out.append((a - n * rad * .7 + j, m + n * (rad * 1.1 + lift) , b - n * rad * .7 - j)); s += l + gap * (1 + rng.normal() * wob)
    return out
