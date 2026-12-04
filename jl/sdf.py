# Sculpting in code: signed-distance shapes in numpy, blended like clay, then turned into a mesh.
# Pure numpy, so it runs the same inside Blender and outside it. Everything is seeded: the same numbers give the same mesh.
import numpy as np

F = np.float32


def v3(*a):
    return np.array(a, dtype=F)


def _len(p):
    return np.sqrt(np.maximum(np.einsum('ij,ij->i', p, p), 1e-14))


def srgb(h):
    """'#rrggbb' -> linear rgb"""
    h = h.lstrip('#'); c = np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)]) / 255
    return tuple(float(x) for x in np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4))


def norm(a):
    a = np.asarray(a, dtype=np.float64)
    return (a / max(np.linalg.norm(a), 1e-12)).astype(F)


# ---------------------------------------------------------------- rotations (degrees; R @ local = world)
def rot(axis, deg):
    x, y, z = np.asarray(axis, float) / np.linalg.norm(axis)
    a = np.radians(deg); c, s = np.cos(a), np.sin(a); C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]], dtype=F)


def euler(rx=0, ry=0, rz=0):
    return (rot((0, 0, 1), rz) @ rot((0, 1, 0), ry) @ rot((1, 0, 0), rx)).astype(F)


def frame(z_to, x_hint=(1, 0, 0)):
    """A rotation whose local +Z points along z_to."""
    z = norm(z_to); x = np.asarray(x_hint, float)
    if abs(float(np.dot(z, x / np.linalg.norm(x)))) > 0.95:
        x = np.array([0, 1, 0.0])
    x = norm(x - np.dot(x, z) * z); y = np.cross(z, x)
    return np.stack([x, y, z], axis=1).astype(F)


# ---------------------------------------------------------------- primitives: each returns f(P (N,3)) -> distance (N,)
def sphere(c, r):
    c = v3(*c)
    return lambda P: _len(P - c) - F(r)


def ellip(c, r, R=None):
    c = v3(*c); r = v3(*r) if np.ndim(r) else v3(r, r, r)
    rr = r * r

    def f(P):
        q = P - c
        if R is not None:
            q = q @ R
        k0 = _len(q / r); k1 = _len(q / rr)
        return k0 * (k0 - 1) / np.maximum(k1, 1e-9)
    return f


def cone(a, b, r1, r2=None):
    """A round cone: a capsule whose ends have different radii."""
    a = v3(*a); b = v3(*b); r2 = r1 if r2 is None else r2
    ba = b - a; l2 = float(ba @ ba)
    if l2 < 1e-10:
        return sphere(a, max(r1, r2))
    rr = r1 - r2; a2 = l2 - rr * rr; il2 = 1.0 / l2
    if a2 <= 0:
        return sphere(a, r1) if r1 > r2 else sphere(b, r2)

    def f(P):
        pa = (P - a).astype(np.float64)
        y = pa @ ba.astype(np.float64); z = y - l2
        q = pa * l2 - np.outer(y, ba)
        x2 = np.einsum('ij,ij->i', q, q)
        y2 = y * y * l2; z2 = z * z * l2
        k = np.sign(rr) * rr * rr * x2
        d = (np.sqrt(x2 * a2 * il2) + y * rr) * il2 - r1
        m = np.sign(y) * a2 * y2 < k
        d[m] = np.sqrt(x2[m] + y2[m]) * il2 - r1
        m = np.sign(z) * a2 * z2 > k
        d[m] = np.sqrt(x2[m] + z2[m]) * il2 - r2
        return d.astype(F)
    return f


def box(c, h, r=0.0, R=None):
    c = v3(*c); h = v3(*h) - F(r)

    def f(P):
        q = P - c
        if R is not None:
            q = q @ R
        q = np.abs(q) - h
        return _len(np.maximum(q, 0)) + np.minimum(q.max(axis=1), 0) - F(r)
    return f


def torus(c, R_major, r, R=None, squash=1.0):
    """Ring in the local XY plane."""
    c = v3(*c)

    def f(P):
        q = P - c
        if R is not None:
            q = q @ R
        a = np.sqrt(q[:, 0] ** 2 + q[:, 1] ** 2) - R_major
        return np.sqrt(a * a + (q[:, 2] / squash) ** 2) * min(1.0, squash) - F(r)
    return f


def halfspace(n, d):
    """Everything on the side the normal points away from: n.p <= d."""
    n = norm(n)
    return lambda P: P @ n - F(d)


def tube(pts, radii, k=0.0):
    """A chain of round cones through pts; radii per point (or one number)."""
    pts = [v3(*p) for p in pts]
    if np.ndim(radii) == 0:
        radii = [radii] * len(pts)
    parts = [cone(pts[i], pts[i + 1], radii[i], radii[i + 1]) for i in range(len(pts) - 1)]
    return union(*parts, k=k)


def bez(p0, p1, p2, p3=None, n=12):
    t = np.linspace(0, 1, n)[:, None]
    p0, p1, p2 = [np.asarray(p, float) for p in (p0, p1, p2)]
    if p3 is None:
        return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t * t * p2
    p3 = np.asarray(p3, float)
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t * t * p2 + t ** 3 * p3


def catmull(pts, n=8):
    """A smooth curve through all the points."""
    P = np.asarray(pts, float)
    P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for i in range(1, len(P) - 2):
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        a, b, c, d = P[i - 1], P[i], P[i + 1], P[i + 2]
        out.append(0.5 * ((2 * b) + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (-a + 3 * b - 3 * c + d) * t ** 3))
    out.append(P[-2][None])
    return np.vstack(out)


# ---------------------------------------------------------------- operations
def smin(a, b, k):
    if k <= 0:
        return np.minimum(a, b)
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * F(k * 0.25)


def smax(a, b, k):
    return -smin(-a, -b, k)


def union(*fs, k=0.0):
    def f(P):
        d = fs[0](P)
        for g in fs[1:]:
            d = smin(d, g(P), k)
        return d
    return f


def sub(a, b, k=0.0):
    return lambda P: smax(a(P), -b(P), k)


def inter(*fs, k=0.0):
    def f(P):
        d = fs[0](P)
        for g in fs[1:]:
            d = smax(d, g(P), k)
        return d
    return f


def grow(a, r):
    return lambda P: a(P) - F(r)


def shell(a, t):
    """A skin of thickness t whose outer face is a's surface."""
    return lambda P: np.abs(a(P) + F(t / 2)) - F(t / 2)


def move(a, t=(0, 0, 0), R=None, s=1.0):
    """Place a shape: scale, rotate (R @ local), translate."""
    t = v3(*t)

    def f(P):
        q = P - t
        if R is not None:
            q = q @ R
        return a(q / F(s)) * F(s)
    return f


def scale3(a, s):
    """Uneven scale (distance stays a safe underestimate)."""
    s = v3(*s)
    return lambda P: a(P / s) * F(float(s.min()))


def mirror_x(a):
    return lambda P: a(P * v3(-1, 1, 1))


def warp(a, fn):
    return lambda P: a(fn(P))


def disp(a, fn):
    return lambda P: a(P) + fn(P).astype(F)


# ---------------------------------------------------------------- noise (hash lattice; seeded)
def _hash(ix, iy, iz, seed):
    h = (ix.astype(np.uint32) * np.uint32(374761393) + iy.astype(np.uint32) * np.uint32(668265263)
         + iz.astype(np.uint32) * np.uint32(2147483647) + np.uint32((seed * 144665) & 0xffffffff))
    h = (h ^ (h >> np.uint32(13))) * np.uint32(1274126177)
    h = (h ^ (h >> np.uint32(16))) * np.uint32(2246822519)
    h ^= h >> np.uint32(13)
    return (h & np.uint32(0xffffff)).astype(F) / F(0xffffff)


def vnoise(P, seed=0):
    """Smooth noise in -1..1."""
    i = np.floor(P).astype(np.int32); f = (P - i).astype(F)
    u = f * f * f * (f * (f * 6 - 15) + 10)
    out = 0
    with np.errstate(over='ignore'):
        for dx in (0, 1):
            wx = u[:, 0] if dx else 1 - u[:, 0]
            for dy in (0, 1):
                wy = u[:, 1] if dy else 1 - u[:, 1]
                for dz in (0, 1):
                    wz = u[:, 2] if dz else 1 - u[:, 2]
                    out = out + wx * wy * wz * _hash(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz, seed)
    return (out * 2 - 1).astype(F)


def fbm(P, octaves=4, seed=0, gain=0.5, lac=2.03):
    a, s, out = 1.0, 0.0, 0
    Q = P.astype(F)
    for o in range(octaves):
        out = out + a * vnoise(Q, seed + o * 17); s += a
        a *= gain; Q = Q * F(lac) + F(13.7)
    return out / F(s)


def worley(P, seed=0):
    """Distance to the nearest and the second nearest of one random point per cell."""
    i = np.floor(P).astype(np.int32); f = P - i
    d1 = np.full(len(P), 9.0, F); d2 = np.full(len(P), 9.0, F)
    with np.errstate(over='ignore'):
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    a, b, c = i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz
                    q = np.stack([dx + _hash(a, b, c, seed), dy + _hash(a, b, c, seed + 1), dz + _hash(a, b, c, seed + 2)], 1) - f
                    d = _len(q.astype(F))
                    nearer = d < d1
                    d2 = np.where(nearer, d1, np.minimum(d2, d)); d1 = np.where(nearer, d, d1)
    return d1, d2


# ---------------------------------------------------------------- mesh
def grad(f, P, e):
    """Unit gradient by four samples."""
    k = np.array([[1, -1, -1], [-1, -1, 1], [-1, 1, -1], [1, 1, 1]], F)
    g = 0
    for s in k:
        g = g + s[None] * f(P + s * F(e))[:, None]
    return (g / _len(g)[:, None]).astype(F)


def evalc(f, P, chunk=400_000):
    if len(P) <= chunk:
        return f(P).astype(F)
    return np.concatenate([f(P[i:i + chunk]).astype(F) for i in range(0, len(P), chunk)])


def mesh(f, lo, hi, h, project=2, block=8, safety=1.8):
    """Surface nets on a grid of spacing h inside the box lo..hi. Returns vertices (N,3) and quads (M,4)."""
    lo = np.asarray(lo, float); hi = np.asarray(hi, float)
    nb = np.maximum(np.ceil((hi - lo) / (h * block)).astype(int), 1)
    n = nb * block + 1                                              # samples per axis
    ax = [lo[i] + h * np.arange(n[i]) for i in range(3)]
    # which blocks can hold surface?
    bc = [lo[i] + h * block * (np.arange(nb[i]) + 0.5) for i in range(3)]
    C = np.stack(np.meshgrid(*bc, indexing='ij'), -1).reshape(-1, 3).astype(F)
    dc = evalc(f, C)
    rad = h * block * np.sqrt(3) / 2 * safety
    active = (np.abs(dc) < rad).reshape(nb)
    D = np.empty(n, F)
    sgn = np.where(dc.reshape(nb) < 0, -1.0, 1.0).astype(F)
    big = np.repeat(np.repeat(np.repeat(sgn, block, 0), block, 1), block, 2) * F(rad)
    D[:-1, :-1, :-1] = big
    D[-1, :, :] = D[-2, :, :]; D[:, -1, :] = D[:, -2, :]; D[:, :, -1] = D[:, :, -2]
    need = np.zeros(n, bool)
    for bx, by, bz in np.argwhere(active):
        need[bx * block:(bx + 1) * block + 1, by * block:(by + 1) * block + 1, bz * block:(bz + 1) * block + 1] = True
    idx = np.argwhere(need)
    P = (lo + idx * h).astype(F)
    D[need] = evalc(f, P)
    del P, idx, need
    inside = D < 0
    # cells with a sign change
    s = np.zeros(tuple(n - 1), np.int8)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                s += inside[dx:n[0] - 1 + dx, dy:n[1] - 1 + dy, dz:n[2] - 1 + dz]
    cell = np.argwhere((s > 0) & (s < 8))
    if len(cell) == 0:
        return np.zeros((0, 3), F), np.zeros((0, 4), np.int32)
    acc = np.zeros((len(cell), 3)); cnt = np.zeros(len(cell))
    i, j, k = cell.T
    corners = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1)]
    val = {c: D[i + c[0], j + c[1], k + c[2]] for c in corners}
    for c in corners:
        for a in range(3):
            if c[a] == 0:
                e = list(c); e[a] = 1; e = tuple(e)
                va, vb = val[c], val[e]
                m = (va < 0) != (vb < 0)
                t = np.where(m, va / np.where(m, va - vb, 1), 0)
                p = np.tile(np.array(c, float), (len(cell), 1)); p[:, a] += t
                acc += p * m[:, None]; cnt += m
    V = lo + (cell + acc / cnt[:, None]) * h
    vid = np.full(tuple(n - 1), -1, np.int32); vid[i, j, k] = np.arange(len(cell))
    quads = []
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        sl0 = [slice(1, n[q] - 1) for q in range(3)]; sl1 = list(sl0)
        sl0[a] = slice(0, n[a] - 1); sl1[a] = slice(1, n[a])
        A = inside[tuple(sl0)]; B = inside[tuple(sl1)]
        e = np.argwhere(A != B)
        if len(e) == 0:
            continue
        off = np.array([1, 1, 1]); off[a] = 0
        g = e + off
        up = A[tuple(e.T)]

        def at(db, dc):
            q = g.copy(); q[:, b] += db; q[:, c] += dc
            return vid[tuple(q.T)]
        q = np.stack([at(-1, -1), at(0, -1), at(0, 0), at(-1, 0)], 1)
        q[~up] = q[~up][:, ::-1]
        quads.append(q)
    Q = np.concatenate(quads)
    V = V.astype(F)
    for _ in range(project):
        d = evalc(f, V); g = np.concatenate([grad(f, V[a:a + 200_000], h * 0.5) for a in range(0, len(V), 200_000)])
        V = V - g * np.clip(d, -h, h)[:, None]
    return V, Q[(Q >= 0).all(1)]


def vnormals(V, Q):
    a = V[Q[:, 2]] - V[Q[:, 0]]; b = V[Q[:, 3]] - V[Q[:, 1]]
    fn = np.cross(a, b); N = np.zeros_like(V)
    for c in range(4):
        np.add.at(N, Q[:, c], fn)
    return (N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)).astype(F)


# ---------------------------------------------------------------- a small clay preview (numpy only, for checking shapes)
def preview(f, views, size=220, span=2.4, centre=(0, 0, 0), paint=None, steps=70, far=8.0):
    """views: list of (azimuth, elevation) in degrees; azimuth 0 looks along +Y (at the front, which faces -Y).
    Returns an RGB uint8 strip, one view after another."""
    out = []
    ctr = v3(*centre)
    for az, el in views:
        a, e = np.radians(az), np.radians(el)
        fwd = v3(-np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), -np.sin(e))
        right = norm(np.cross(fwd, (0, 0, 1))); up = np.cross(right, fwd)
        u = (np.arange(size) + 0.5) / size - 0.5
        X, Y = np.meshgrid(u * span, -u * span)
        o = ctr - fwd * F(far / 2) + X.reshape(-1, 1).astype(F) * right + Y.reshape(-1, 1).astype(F) * up
        t = np.zeros(len(o), F); alive = np.ones(len(o), bool); hit = np.zeros(len(o), bool)
        for _ in range(steps):
            ids = np.where(alive)[0]
            if len(ids) == 0:
                break
            d = f((o[ids] + fwd * t[ids][:, None]).astype(F))
            h = d < 0.0015 * span
            hit[ids[h]] = True; alive[ids[h]] = False
            t[ids] += np.maximum(d, 0.0008) * 0.8
            alive[ids[t[ids] > far]] = False
        img = np.tile(np.linspace(0.30, 0.18, size)[:, None, None], (1, size, 3)).reshape(-1, 3)
        ids = np.where(hit)[0]
        if len(ids):
            P = (o[ids] + fwd * t[ids][:, None]).astype(F)
            N = grad(f, P, 0.003 * span)
            base = paint(P, N) if paint else np.tile(np.array([[0.80, 0.55, 0.42]]), (len(P), 1))
            key = norm(-fwd * 0.6 + right * -0.6 + up * 0.75); rim = norm(fwd * 0.6 + right * 0.7 + up * 0.3)
            kd = np.clip(N @ key, 0, 1); rm = np.clip(N @ rim, 0, 1) ** 2; fl = 0.5 + 0.5 * (N @ up)
            # a cheap contact shadow
            ao = np.clip(0.35 + 0.65 * f((P + N * F(0.06 * span / 2)).astype(F)) / (0.06 * span / 2), 0.2, 1)
            hv = norm(key - fwd); sp = np.clip(N @ hv, 0, 1) ** 40
            c = base * (kd[:, None] * 0.85 + 0.22 * fl[:, None]) * ao[:, None] + rm[:, None] * np.array([0.25, 0.32, 0.45]) + sp[:, None] * 0.12
            img[ids] = c
        out.append((np.clip(img, 0, 1) ** (1 / 1.8) * 255).astype(np.uint8).reshape(size, size, 3))
    return np.concatenate(out, 1)
