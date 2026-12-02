# Painted clay skin for hands, shirt cuffs, a plain velvet curtain. No side effects on import.
import numpy as np, bpy
from mathutils import Matrix
from . import bl, sdf as S, hand as H, mats as M


def skin_paint(hd, R=None):
    base = np.array(M.srgb('#d9a27e')); warm = np.array(M.srgb('#c9735a')); pale = np.array(M.srgb('#efcdb4')); deep = np.array(M.srgb('#a8604a'))

    def f(P, N):
        tips, kn, nail = hd.paint_masks(P)
        c = np.tile(base, (len(P), 1))
        n = S.fbm(P * 2.2, 3, 5)[:, None]
        c = c * (1 + n * .10)
        c = c + (warm - c) * np.clip(tips * .75 + kn * .65, 0, .85)[:, None]
        palm = np.clip(-N[:, 2], 0, 1)
        c = c + (pale - c) * (palm * .25 * (1 - tips))[:, None]
        c = c + (np.array(M.srgb('#e9b9a2')) - c) * (nail * .8)[:, None]
        return np.clip(c, 0, 1)
    return f


def clay_disp(P, N):
    d1, d2 = S.worley(P * 3.4 + 7.1, 11)
    facets = np.clip(d1, 0, .8) * -.030
    return facets * .55 + S.fbm(P * 5, 3, 3) * .010 + S.fbm(P * 16, 2, 9) * .003


def ring_mesh(r0, r1, y0, y1, thick, seed, flat=.80, n=48, s=120):
    th = np.linspace(0, 2 * np.pi, s, endpoint=False); y = np.linspace(y0, y1, n); V = []
    for off in (0, -thick):
        for k in range(n):
            f = k / (n - 1); r = r0 + (r1 - r0) * f + off
            rr = r + .016 * np.sin(3 * th + seed + f * 3) + .010 * np.sin(5 * th - f * 6 + seed) + .014 * np.sin(f * 12 + np.sin(th + seed) * 1.5)
            V.append(np.stack([rr * np.cos(th), np.full_like(th, y[k]), rr * np.sin(th) * flat], 1))
    V = np.concatenate(V); q = []
    for k in range(n - 1):
        for sd in (0, 1):
            a = (sd * n + k) * s + np.arange(s); b = (sd * n + k) * s + (np.arange(s) + 1) % s
            qq = np.stack([a, b, b + s, a + s], 1); q.append(qq if sd else qq[:, ::-1])
    a = np.arange(s); b = (np.arange(s) + 1) % s; q.append(np.stack([a, b, b + n * s, a + n * s], 1))
    uv = np.stack([np.tile(th * (r0 + r1) / 2, 2 * n), np.repeat(np.tile(y, 2), s)], 1)
    return V, np.concatenate(q), uv


def put_hand(pose, skin, wrist, up, face, left, hs, cuff, frm, rot=0.0, style=None, h=.018):
    """Hand at a wrist. Fingers point 'up' degrees above the forearm's own direction, the palm turns toward 'face'."""
    hd = H.Hand(pose, style)
    ob = bl.sculpt('hand_' + pose, hd.f, (-.95, -1.15, -.95), (.75, 1.75, .45), h, skin, disp=clay_disp, paint=skin_paint(hd))
    nm = bpy.data.materials.get('nail') or M.plain('nail', S.srgb('#e7bda6'), .28, coat=.3, sss=.3)
    nails = [bl.sculpt('nail', nf, np.array(zc) - .16, np.array(zc) + .16, .010, nm) for nf, zc in zip(hd.nails, hd.nail_c)]
    frm = np.asarray(frm, float); frm /= np.linalg.norm(frm)
    z = np.array([0, 0, 1.0]); ang = np.radians(up)
    hor = frm - (frm @ z) * z
    Y = frm * np.cos(ang) + (z - (z @ frm) * frm) / np.linalg.norm(z - (z @ frm) * frm) * np.sin(ang); Y /= np.linalg.norm(Y)
    f = np.asarray(face, float); f = f - (f @ Y) * Y; f /= np.linalg.norm(f)      # palm normal
    Zax = -f
    X = np.cross(Y, Zax)
    R = np.stack([X, Y, Zax], 1)
    if rot:
        R = S.rot(Y, rot) @ R
    root = bl.empty('h', tuple(wrist))
    Mx = Matrix(R.tolist()).to_4x4()
    if left:
        Mx = Mx @ Matrix.Diagonal((-1, 1, 1, 1))
    Mx = Matrix.Translation([float(a) for a in wrist]) @ Mx @ Matrix.Scale(hs, 4) @ Matrix.Translation((0, .62, 0))
    ob.matrix_world = Mx
    for q in nails: q.matrix_world = Mx
    if cuff is not None:
        V, Q, uv = ring_mesh(.33, .345, -.72, -1.2, .035, 1.0)
        o = bl.make_mesh('cuff', V, Q, cuff, uv=uv); o.matrix_world = Mx
    return ob, Mx


def curtain(y=3.2, w=8, z0=-.2, z1=7, folds=3.1, amp=.28):
    x = np.linspace(-w, w, 900); z = np.linspace(z0, z1, 24)
    X, Z = np.meshgrid(x, z, indexing='ij')
    Y = y + amp * np.sin(X * folds + .6 * np.sin(X * .9)) + .1 * np.sin(X * 7.3 + 1) + .03 * np.sin(Z * 1.1 + X)
    V = np.stack([X, Y, Z], -1).reshape(-1, 3); nz = len(z)
    i = (np.arange(899)[:, None] * nz + np.arange(nz - 1)[None]).ravel()
    return V, np.stack([i, i + nz, i + nz + 1, i + 1], 1)
