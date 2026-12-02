# The crossed-fingers hand: close up (clay, tweed cuff), then the mirror test.
import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, bpy
from jl import bl, sdf as S, hand as H, mats as M, post
A = bl.args(pose='cross', view='palm', w=720, h=720, spp=64, name='hand')
bl.reset()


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


if __name__ == '__main__':
    hd = H.Hand(A['pose'])
    skin = M.clay('skin', scale=1.4, sss=.28, rough=.5)
    hand = bl.sculpt('hand', hd.f, (-.95, -1.15, -.95), (.75, 1.75, .45), .012, skin, disp=clay_disp, paint=skin_paint(hd))
    root = bl.empty('root')
    hand.parent = root
    nm = M.plain('nail', M.srgb('#e7bda6'), .28, coat=.3, sss=.3)
    for nf, zc in zip(hd.nails, hd.nail_c):
        q = bl.sculpt('nail', nf, np.array(zc) - .16, np.array(zc) + .16, .010, nm); q.parent = root
    # a shirt cuff and a tweed sleeve
    cuffm = M.cloth('shirt', M.srgb('#e9e4d8'), M.srgb('#d9d2c2'), uvscale=70, kind='plain', flecks=0)
    twd = M.cloth('tweed', M.srgb('#6a4a22'), M.srgb('#a77c3c'), uvscale=26, kind='herringbone', fleck=M.srgb('#c9402a'))

    def ring(name, r0, r1, y0, y1, mat, thick, seed, flat=.80):
        n = 72; th = np.linspace(0, 2 * np.pi, 160, endpoint=False); y = np.linspace(y0, y1, n)
        V = []
        for side, off in ((1, 0), (-1, -thick)):
            for k in range(n):
                f = k / (n - 1); r = r0 + (r1 - r0) * f + off
                wob = .018 * np.sin(3 * th + seed + f * 3) + .012 * np.sin(5 * th - f * 6 + seed) + .02 * np.sin(f * 14 + np.sin(th + seed) * 1.5)
                rr = r + wob
                V.append(np.stack([rr * np.cos(th), np.full_like(th, y[k] + .010 * np.sin(th * 2 + seed)), rr * np.sin(th) * flat], 1))
        V = np.concatenate(V); q = []
        s = 160
        for k in range(n - 1):
            for sd in (0, 1):
                a = (sd * n + k) * s + np.arange(s); b = (sd * n + k) * s + (np.arange(s) + 1) % s
                qq = np.stack([a, b, b + s, a + s], 1); q.append(qq if sd else qq[:, ::-1])
        a = np.arange(s); b = (np.arange(s) + 1) % s; q.append(np.stack([a, b, b + n * s, a + n * s], 1))
        uv = np.stack([np.tile(th * (r0 + r1) / 2, 2 * n), np.repeat(np.tile(y, 2), s)], 1)
        o = bl.make_mesh(name, V, np.concatenate(q), mat, uv=uv); o.parent = root
        md = o.modifiers.new('b', 'BEVEL'); md.width = .012; md.segments = 2; md.limit_method = 'ANGLE'
        return V, np.concatenate(q), o
    ring('cuff', .335, .345, -.74, -1.25, cuffm, .035, 1.0)
    V, Q, o = ring('sleeve', .415, .50, -.93, -2.6, twd, .06, 2.2)
    cols = np.tile(np.array(M.srgb('#9a7238')), (len(V), 1))
    fz = bl.fuzz('fz', V, Q, 9000, .05, .0016, M.fibre('fz'), cols, seed=4); fz.parent = root
    root.rotation_euler = (np.radians(90), 0, np.radians(180 if A['view'] == 'palm' else 0))
    root.location = (0, 0, 0)
    # a dim warm room
    bl.world((.05, .045, .06), .6)
    bl.light('AREA', (-2.6, -3.2, 3.2), (0, 0, .3), 260, bl.kelvin(3600), 1.2)
    bl.light('AREA', (3.0, 1.6, 2.0), (0, 0, .3), 220, bl.kelvin(6800), 1.0)
    bl.light('AREA', (-2.4, 2.2, .2), (0, 0, .3), 60, (1.0, .35, .25), .8)
    back = M.velvet('v', M.srgb('#3a0d12'), M.srgb('#a32a2a'))
    x = np.linspace(-8, 8, 900); z = np.linspace(-6, 6, 4)
    X, Z = np.meshgrid(x, z, indexing='ij'); Y = 3.2 + .28 * np.sin(X * 3.1 + .6 * np.sin(X * .9)) + .10 * np.sin(X * 7.3 + 1)
    V = np.stack([X, Y, Z], -1).reshape(-1, 3); i = np.arange(899)[:, None] * 4 + np.arange(3)[None]; i = i.ravel()
    bl.make_mesh('curtain', V, np.stack([i, i + 4, i + 5, i + 1], 1), back)
    bl.camera((0, -6.2, .25), (0, 0, .12), 60, fstop=.5, focus=(0, -.3, .4))
    bl.render(f"out/{A['name']}", A['w'], A['h'], A['spp'], look=dict(exposure=.1))
