# Direction 1, the Friday robber, assembled: her head under the balaclava she knitted, her big round glasses on top of it,
# her silver bun out through the hole she left in the top. The body comes later, in the same clay as Frank.
import numpy as np, bpy, math
from jl import bl, sdf as S, mats as M, wool as W
from jl.sdf import srgb, v3
from . import frank, gran_head as GH

HAIR_D, HAIR_L, HAIR_T = srgb('#5a5e63'), srgb('#d3d6da'), srgb('#eceef1')       # silver, a few darker threads in it
SCALE = .50                         # her head in the film (Frank's is .56); the face sheet uses Frank's, for the same framing


# ------------------------------------------------------------------------------------------------ materials
def knit_mat(name='g_knit', g=GH.GAUGE):
    """Hand-knitted wool: colour from the paint, V stitches from the knit coordinates ('uv2'), a twist in the yarn, sheen."""
    m, t = M.new(name)
    col = M.attr(t, 'Col')
    sp = M.nd(t, 'ShaderNodeSeparateXYZ', {0: M.attr(t, 'uv2', 'Vector')})
    u = M.mth(t, 'DIVIDE', sp.outputs[0], g); v = M.mth(t, 'DIVIDE', sp.outputs[1], g * .72)
    ac = M.mth(t, 'ABSOLUTE', M.mth(t, 'SUBTRACT', M.mth(t, 'FRACT', u), .5))
    r = M.mth(t, 'SUBTRACT', M.mth(t, 'FRACT', M.mth(t, 'ADD', v, M.mth(t, 'MULTIPLY', ac, 1.15))), .5)
    a = M.mth(t, 'DIVIDE', M.mth(t, 'ABSOLUTE', M.mth(t, 'SUBTRACT', ac, .25)), .25)
    l1 = M.mth(t, 'MAXIMUM', M.mth(t, 'SUBTRACT', 1.0, M.mth(t, 'MULTIPLY', a, a)), 0.0)
    l2 = M.mth(t, 'MAXIMUM', M.mth(t, 'SUBTRACT', 1.0, M.mth(t, 'POWER', M.mth(t, 'DIVIDE', M.mth(t, 'ABSOLUTE', r), .52), 2.2)), 0.0)
    leg = M.mth(t, 'POWER', M.mth(t, 'MULTIPLY', l1, l2), .7)
    ply = M.mth(t, 'SINE', M.mth(t, 'MULTIPLY', M.mth(t, 'ADD', r, M.mth(t, 'MULTIPLY', ac, 1.6)), 18.0))           # the twist of the plies
    h = M.mth(t, 'ADD', leg, M.mth(t, 'MULTIPLY', M.mth(t, 'MULTIPLY', ply, leg), .14))
    co = M.coord(t)
    fz = M.noise(t, co, 140, 4, .7)
    b = M.bump(t, h, .62, .010)
    b = M.bump(t, fz, .30, .003, b)
    shade = M.maprange(t, leg, 0, 1, .74, 1.04)
    base = M.mixc(t, 1.0, col, M.nd(t, 'ShaderNodeCombineColor', {0: shade, 1: shade, 2: shade}).outputs[0], 'MULTIPLY')
    p = M.principled(t, color=base, rough=.90, spec=.18, sheen=.65, sheen_rough=.35, sheen_tint=(1, .96, .96), normal=b, sss=.06, sss_r=(1, .35, .3), sss_s=.01)
    M.out(t, p); return m


def tortoise(name='g_tort'):
    """Tortoiseshell acetate: dark brown, amber clouds, polished."""
    m, t = M.new(name); co = M.coord(t)
    n1 = M.noise(t, co, 6.5, 4, .62, 1.6); n2 = M.noise(t, co, 24, 3, .6)
    f = M.mth(t, 'ADD', n1.outputs[0], M.mth(t, 'MULTIPLY', M.mth(t, 'SUBTRACT', n2.outputs[0], .5), .45))
    base = M.ramp(t, f, [(.36, srgb('#1c0b05')), (.47, srgb('#3e1a0a')), (.56, srgb('#7c3d12')), (.63, srgb('#b9711f')), (.71, srgb('#5a280c'))])
    M.out(t, M.principled(t, color=base, rough=.20, spec=.55, coat=1.0, coat_rough=.04, sss=.20, sss_r=(1, .45, .2), sss_s=.01)); return m


def lens_mat(name='g_lens'):
    """Thin glass: lets light (and shadow rays) straight through, reflects at a glance."""
    m, t = M.new(name)
    tr = M.nd(t, 'ShaderNodeBsdfTransparent', {0: (.965, .975, .96, 1)})
    gl = M.principled(t, color=(1, 1, 1), metal=1.0, rough=.03)
    fr = M.nd(t, 'ShaderNodeFresnel', {0: 1.25})                     # weaker than real glass: her eyes matter more
    mx = M.nd(t, 'ShaderNodeMixShader', {0: M.mth(t, 'MULTIPLY', fr, .55), 1: tr, 2: gl})
    M.out(t, mx); return m


def materials():
    m = {}
    m['skin'] = M.clay('g_skin', scale=1.0, sss=.20, rough=.58, sss_s=.035, prints=.14, lumps=.26)
    m['eye'] = frank.eye_mat('g_eye', iris='#8396a8', pupil=.947, iris_c=.858)
    m['knit'] = knit_mat()
    m['fz'] = M.fibre('g_fz', .95, .7)
    m['hair'] = M.fibre('g_hair', .42, .55)
    m['tort'] = tortoise()
    m['lens'] = lens_mat()
    m['rivet'] = M.metal('g_rivet', (.80, .78, .74), .22)
    m['pin'] = M.metal('g_pin', (.10, .10, .11), .32)
    m['lash'] = M.plain('g_lash', srgb('#3b2721'), .6)
    m['wet'] = M.glass('g_wet', (1, 1, 1), .02, 1.33)
    tm_, tt_ = M.new('g_tear'); M.out(tt_, M.principled(tt_, color=(.90, .96, 1.0), rough=.03, spec=.9, coat=1.0, trans=.45, ior=1.33, emit=(.75, .88, 1), emit_s=.85))
    m['tear'] = tm_
    m['teeth'] = M.plain('g_teeth', srgb('#efe8d6'), .25, coat=.5, sss=.2)
    m['tongue'] = M.clay('g_tongue', color=srgb('#b4454c'), use_col=False, scale=1.2, rough=.32, sss=.3)
    return m


# ------------------------------------------------------------------------------------------------ the head
def head(E, h=.0125, detail=1.0, fur=1.0, parent=None, m=None):
    """Head units; returns its root empty and the Head. Scale and place the root."""
    m = m or materials(); d = 1 / detail
    hd = GH.Head(E); root = parent or bl.empty('gran_head')

    def keep(o): o.parent = root; return o
    keep(bl.sculpt('g_head', hd.f, (-.95, -1.12, -1.14), (.95, .86, 1.02), h * d, m['skin'], disp=frank.clay_disp(amp=.8), paint=hd.paint))
    # eyes
    for k, c in GH.EYE.items():
        th = np.linspace(.001, np.pi - .001, 48); o = bl.lathe('g_eye', [(GH.EYE_R * np.sin(a), GH.EYE_R * np.cos(a)) for a in th[::-1]], m['eye'], seg=64)
        o.location = [float(x) for x in c]; g = E['gaze']; o.rotation_euler = (-g[1], 0, g[0] + (.04 if k == 'r' else -.04)); keep(o)
    lids(hd, E, m, keep)
    brows(hd, E, fur, keep)
    mouth(hd, E, m, keep)
    mask(hd, E, m, keep, d, fur)
    glasses(hd, m, keep)
    bun(hd, m, keep, fur)
    return root, hd


def lids(hd, E, m, keep):
    """Shut eyes get one dark curved line (a happy crescent); open ones a fine line of lashes on the upper lid."""
    if E.get('squeeze'):
        for k, c in GH.EYE.items():
            R_ = GH.EYE_R + .060
            pts = [(c[0] + x, c[1] - math.sqrt(max(R_ ** 2 - x ** 2, 1e-4)), c[2] - .010 + .052 * (1 - (x / .155) ** 2)) for x in np.linspace(-.150, .150, 15)]
            keep(bl.tube_mesh('g_lashline', pts, np.interp(np.linspace(0, 1, 15), [0, .3, .7, 1], [.004, .012, .012, .004]), m['lash'], seg=10))
        return
    for k, c in GH.EYE.items():
        s = -1 if k == 'r' else 1
        n, lo = hd.lid_planes[k]
        for which, nn, r_, rad, mat in (('up', n, GH.EYE_R + .021, .0062, m['lash']), ('wet', lo, GH.EYE_R + .010, .0045, m['wet'])):
            if which == 'wet' and not E.get('glint'):
                continue
            e1 = np.array([1.0, 0, 0]) - nn * nn[0]; e1 /= np.linalg.norm(e1)
            e2 = np.cross(nn, e1); e2 = e2 if e2[1] < 0 else -e2
            ph = np.radians(np.linspace(14, 166, 26))
            pts = c[None] + r_ * (np.cos(ph)[:, None] * e1 + np.sin(ph)[:, None] * e2)
            tap = np.sin(np.linspace(0, np.pi, 26)) ** .6
            if which == 'up':                                          # heavier at the outer corner
                tap = tap * (1 + .5 * np.clip((pts[:, 0] - c[0]) * s / .12, 0, 1))
            keep(bl.tube_mesh('g_' + which, pts, rad * (.25 + .75 * tap), mat, seg=8))
        if E.get('glint'):                                             # a tear welling on each lower lid, not falling: she won't let it
            q = c + (GH.EYE_R + .018) * (np.cos(np.radians(80 + 14 * s)) * e1 + np.sin(np.radians(80 + 14 * s)) * e2) + v3(0, -.004, .006)
            keep(bl.sculpt('g_tear', S.ellip(tuple(q), (.052 if k == 'l' else .040, .026, .026)), q - .09, q + .09, .004, m['tear']))


def brows(hd, E, fur, keep):
    fb = M.fibre('g_brow', .7, .45)
    for k in 'rl':
        sd = 3 if k == 'r' else 8
        path = hd.brow_path(k)
        nn = S.grad(hd.f, path.astype(np.float32), .01)
        path = GH.snap(hd.f, path) + nn * .016
        b, lock = W.along(path, GH.Head.BROW_R, int(800 * fur), locks=10, seed=sd + 20, span=(.30, .55), start=(0, .72), tight=.5, wave=.16, freq=4, twist=.8, k=12)
        keep(bl.strands('g_brow', b, .0070 * np.linspace(1, .25, 12), fb, W.shade(len(b), srgb('#3d3631'), srgb('#7a7069'), sd, lock)))      # pencilled in, darker than her hair


def mouth(hd, E, m, keep):
    w, mz, lowz, sk, my, upz = hd.mouth
    oc = E['open']
    if oc > .12 and E.get('tongue', 0) or oc > .3:
        keep(bl.sculpt('g_tongue', S.ellip((sk, my + .16, lowz + .06), (w * .50, .12, .045 + .02 * oc)), (-.6, -1, -1.3), (.6, 0, 0), .016, m['tongue']))
    if oc > .03 and (E.get('teeth', 0) or oc > .3):
        top = S.inter(S.box((sk, my + .10, upz - .030), (w * .74, .085, .040), .022), S.ellip((sk, my + .19, upz - .02), (w * .82, .20, .30)))
        for j in range(-3, 4):                                        # the gaps between her (very good) teeth
            top = S.sub(top, S.box((sk + j * w * .21, my + .05, upz - .06), (.0035, .09, .035)), k=.006)
        keep(bl.sculpt('g_teeth', top, (-.6, -1.1, -1.2), (.6, .1, .1), .010, m['teeth']))
        if oc > .45:
            bot = S.inter(S.box((sk, my + .13, lowz + .032), (w * .62, .08, .030), .02), S.ellip((sk, my + .21, lowz + .02), (w * .70, .20, .30)))
            keep(bl.sculpt('g_teeth', bot, (-.6, -1.1, -1.3), (.6, .1, .1), .010, m['teeth']))


def mask(hd, E, m, keep, d=1.0, fur=1.0):
    """The balaclava: knitted, fuzzy, a bit wonky."""
    ob, V, Q, N, cols = bl.sculpt('g_mask', hd.mask, (-1.0, -1.12, -1.21), (1.0, 1.0, 1.10), .0088 * d, m['knit'], disp=hd.knit_disp, paint=hd.mask_paint,
                                  uv=lambda P, N: GH.knit_uv(P), keep=True)
    keep(ob)
    out = np.clip((N * S.grad(hd.under, V.astype(np.float32), .01)).sum(1) * 2, 0, 1)
    keep(bl.fuzz('g_maskfz', V, Q, int(20000 * fur), .030, .0010, m['fz'], cols, seed=17, lift=.45, curl=1.1, k=6, weight=out + .001, col_jitter=.08))
    # the end of the yarn she never wove in, hanging at the back of her neck
    start = GH.snap(hd.mask_solid, [(.20, .50, -.52)], off=.012)[0]
    path = np.array([start, start + v3(.03, .06, -.07), start + v3(.06, .085, -.18), start + v3(.05, .085, -.30), start + v3(.09, .070, -.40), start + v3(.12, .08, -.46)], float)
    p, lock = W.along(S.catmull(path, 6), (.017, .018, .018, .017, .016, .010), 110, locks=2, seed=33, span=(.92, 1.0), start=(0, .04), tight=.12, wave=.0,
                      twist=16.0, k=30)
    keep(bl.strands('g_yarnend', p, .0048 * np.concatenate([np.ones(25), np.linspace(1, .5, 5)]), m['fz'], W.shade(len(p), srgb('#a8204f'), srgb('#d4497c'), 34, lock, .3)))


def glasses(hd, m, keep):
    for r in hd.rims:
        keep(bl.tube_mesh('g_rim', r, hd.RR, m['tort'], seg=14, closed=True, squash=.80))
    keep(bl.tube_mesh('g_bridge', hd.bridge, .021, m['tort'], seg=12))
    for k, c in hd.lens_frames.items():
        c, Rk = c
        keep(lens(c, Rk, hd.RL - .004, m['lens']))
    for j, tp in enumerate(hd.temples):
        keep(bl.tube_mesh('g_temple', tp, np.concatenate([[.030, .027], np.full(len(tp) - 2, .022)]), m['tort'], seg=12, squash=.62))
        s = -1 if j == 0 else 1
        c, Rk = hd.lens_frames['r' if j == 0 else 'l']
        for a in (np.radians(18), np.radians(30)):                     # the two little silver rivets at the corners
            p = c + Rk @ v3(s * (hd.RL + .004) * np.cos(a), -hd.RR * .85, (hd.RL + .004) * np.sin(a))
            o = bl.lathe('g_rivet', [(.010 * np.sin(t_), .006 * np.cos(t_)) for t_ in np.linspace(.001, np.pi / 2, 6)[::-1]] + [(0, 0)], m['rivet'], seg=12)
            o.location = [float(x) for x in p]; o.rotation_euler = (math.radians(90), 0, 0); keep(o)


def lens(c, Rk, rad, mat, bulge=.016, n=7, seg=48):
    th = np.linspace(0, 2 * np.pi, seg, endpoint=False); V = []
    for i in range(n + 1):
        f = max(i / n, .02); y = -bulge * (1 - f * f)
        V.append(np.stack([rad * f * np.cos(th), np.full(seg, y), rad * f * np.sin(th)], 1))
    V = np.concatenate(V) @ np.asarray(Rk, float).T + c
    q = []
    for i in range(n):
        a = i * seg + np.arange(seg); b = i * seg + (np.arange(seg) + 1) % seg
        q.append(np.stack([a, b, b + seg, a + seg], 1))
    return bl.make_mesh('g_lens', V, np.concatenate(q), mat)


def bun(hd, m, keep, fur=1.0):
    """A neat silver bun: her hair wound round and round into a dome, pinned, out through the hole in the knit."""
    top, d = hd.bun()
    R = S.frame(d).astype(float)

    def L(p):
        return np.asarray(p, float) @ R.T + top
    rng = np.random.default_rng(101)
    # the dome: hair wrapped round it in long arcs, each a little higher at the end than the start, layered
    n = int(12000 * fur); k = 28
    rx, rz, zc = .262, .272, .185
    ph0 = rng.uniform(-.45, 1.30, n); dph = rng.uniform(.05, .22, n) * np.sign(rng.normal(size=n) + .6)
    th0 = rng.uniform(0, 2 * np.pi, n); dth = rng.uniform(1.6, 3.6, n)
    lay = rng.uniform(0, .024, n) ** 1.3
    u_ = np.linspace(0, 1, k)[None]
    ph = np.clip(ph0[:, None] + dph[:, None] * u_, -.5, 1.42); th = th0[:, None] + dth[:, None] * u_
    wob = .006 * np.sin(th * 3 + ph0[:, None] * 5)
    rr = rx * np.cos(ph) + lay[:, None] + wob; zz = zc + rz * np.sin(ph) + lay[:, None] * .6
    p = L(np.stack([rr * np.cos(th), rr * np.sin(th), zz], -1).reshape(-1, 3)).reshape(n, k, 3)
    lock = rng.integers(0, 40, n)
    c = W.shade(n, HAIR_D, HAIR_L, 102, lock, .35)
    keep(bl.strands('g_bun', p, .0062 * np.concatenate([np.linspace(.5, 1, 4), np.ones(k - 8), np.linspace(1, .35, 4)]), m['hair'], c))
    # one twist of rope round its waist, so it reads as wound, not moulded
    t = np.linspace(0, 1, 60); a = t * 2 * np.pi * 1.08 + .4
    path = L(np.stack([(.258 + .014 * np.sin(t * 9)) * np.cos(a), (.258 + .014 * np.sin(t * 9)) * np.sin(a), .125 + .065 * t], 1))
    p2, lock2 = W.along(path, (.052, .060, .060, .052), int(2600 * fur), locks=14, seed=106, span=(.30, .55), start=(0, .7), tight=.3, wave=.05, freq=5, twist=2.6, k=24)
    keep(bl.strands('g_twist', p2, .0056 * np.linspace(1, .4, 24), m['hair'], W.shade(len(p2), HAIR_D, HAIR_L, 107, lock2, .3)))
    # the hair gathered up from her scalp, showing in the ring of the hole
    n = int(1400 * fur)
    a = rng.uniform(0, 2 * np.pi, n); sw = .25 + rng.normal(size=n) * .05
    r0 = .262 + rng.normal(size=n) * .012
    roots = GH.snap(hd.f, L(np.stack([r0 * np.cos(a), r0 * np.sin(a), np.full(n, -.03)], 1)))
    mid = L(np.stack([.245 * np.cos(a + sw * .5), .245 * np.sin(a + sw * .5), np.full(n, .045)], 1))
    end = L(np.stack([.215 * np.cos(a + sw), .215 * np.sin(a + sw), np.full(n, .095)], 1))
    uu = np.linspace(0, 1, 9)[None, :, None]
    gp = (1 - uu) ** 2 * roots[:, None] + 2 * (1 - uu) * uu * mid[:, None] + uu ** 2 * end[:, None]
    keep(bl.strands('g_gather', gp, .0052 * np.linspace(1, .5, 9), m['hair'], W.shade(n, HAIR_D, HAIR_L, 104, None, .9)))
    # a few that won't stay put
    n2 = int(16 * max(fur, .5)); a = rng.uniform(0, 2 * np.pi, n2); pp = rng.uniform(-.2, 1.1, n2)
    base = L(np.stack([(rx + .012) * np.cos(pp) * np.cos(a), (rx + .012) * np.cos(pp) * np.sin(a), zc + rz * np.sin(pp)], 1))
    up_ = base - L((0, 0, zc - .06)); up_ /= np.linalg.norm(up_, axis=1, keepdims=True)
    side = rng.normal(size=(n2, 3)) * .6; ln = rng.uniform(.035, .075, n2)[:, None, None]; u_ = np.linspace(0, 1, 8)[None, :, None]
    fly = base[:, None] + (up_[:, None] * (.6 - .3 * u_) + side[:, None] * u_) * ln * u_ * 1.4
    keep(bl.strands('g_fly', fly, .0034 * np.linspace(1, .3, 8), m['hair'], W.shade(n2, HAIR_D, HAIR_T, 105)))
    # two bobby pins
    for j, (ang, hh, tw) in enumerate(((.9, .25, .35), (3.6, .30, -.25))):
        o = L((.272 * np.cos(ang), .272 * np.sin(ang), hh)); i_ = L((.10 * np.cos(ang + tw), .10 * np.sin(ang + tw), hh + .06))
        dv = i_ - o; dv /= np.linalg.norm(dv); sd = np.cross(dv, d); sd /= np.linalg.norm(sd)
        pin = [o + dv * .13 + sd * .012, o + sd * .012 - dv * .004, o - dv * .014, o - sd * .012 - dv * .004, o - sd * .012 + dv * .13]
        keep(bl.tube_mesh('g_pin', S.catmull(pin, 5), .0065, m['pin'], seg=8))
