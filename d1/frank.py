# Direction 1, the pilot's contestant, assembled: head (with wool, eyes), later the body.
import numpy as np, bpy, math
from jl import bl, sdf as S, mats as M, wool as W
from jl.sdf import srgb, v3
from . import frank_head as FH

HAIR_D, HAIR_L, HAIR_T = srgb('#1d1715'), srgb('#57493f'), srgb('#d8cdbd')


def eye_mat(name='eye', iris='#6a3f1c', pupil=.935, iris_c=.865, size=1.0):
    m, t = M.new(name); co = M.coord(t)
    nv = M.nd(t, 'ShaderNodeVectorMath', {0: co}, operation='NORMALIZE'); d = M.nd(t, 'ShaderNodeVectorMath', {0: nv, 1: (0, -1, 0)}, operation='DOT_PRODUCT').outputs['Value']
    base = M.mixc(t, M.maprange(t, d, iris_c - .012, iris_c + .004).outputs[0], srgb('#ece6d8'), srgb('#2a160a'))
    base = M.mixc(t, M.maprange(t, d, iris_c + .004, iris_c + .025).outputs[0], base, srgb(iris))
    base = M.mixc(t, M.maprange(t, d, pupil - .006, pupil + .006).outputs[0], base, (.004, .004, .005))
    vein = M.noise(t, co, 9, 4, .7, 2.0); edge = M.maprange(t, d, .75, .25)
    base = M.mixc(t, M.mth(t, 'MULTIPLY', M.maprange(t, vein.outputs[0], .52, .62), M.mth(t, 'MULTIPLY', edge, .28)).outputs[0], base, srgb('#b4554a'))
    M.out(t, M.principled(t, color=base, rough=.18, spec=.5, coat=1.0, coat_rough=.02, sss=.15, sss_r=(1, .5, .4), sss_s=.02)); return m


def clay_disp(scale=1.0, amp=1.0, seed=0):
    def f(P, N):
        d1, _ = S.worley(P * 3.1 * scale + seed, 11 + seed)
        return (np.clip(d1, 0, .8) * -.028 + S.fbm(P * 6 * scale, 3, 3 + seed) * .008 + S.fbm(P * 19 * scale, 2, 9 + seed) * .0032) * amp
    return f


def lidify(p, lift):
    """The comb-over lifts like a lid: everything turns about a hinge at his right temple, the far end most."""
    if not lift: return p
    h = np.array([-.585, 0, .50]); d = p - h; w = np.clip((p[..., 0] + .56) / .9, 0, 1) ** .7; a = math.radians(44) * lift * (.55 + .45 * w) * np.clip((p[..., 0] + .61) / .10, 0, 1)
    o = p.copy(); o[..., 0] = h[0] + d[..., 0] * np.cos(a) - d[..., 2] * np.sin(a); o[..., 2] = h[2] + d[..., 0] * np.sin(a) + d[..., 2] * np.cos(a); return o


def head(E, h=.016, skin=None, parent=None, fur=1.0, lift=0.0):
    """Head units; returns its root empty. Scale and place the root."""
    hd = FH.Head(E); root = parent or bl.empty('frank_head')
    skin = skin or M.clay('frank_skin', scale=1.0, sss=.30, rough=.56, sss_s=.06, prints=.22, lumps=.15)
    def keep(o): o.parent = root; return o
    keep(bl.sculpt('head', hd.f, (-1.10, -1.38, -1.45), (1.10, .95, 1.12), h, skin, disp=clay_disp(), paint=hd.paint))
    em = eye_mat()
    for k, c in FH.EYE.items():
        th = np.linspace(0.001, np.pi - .001, 48); o = bl.lathe('eye', [(FH.EYE_R * np.sin(a), FH.EYE_R * np.cos(a)) for a in th[::-1]], em, seg=64)
        o.location = [float(x) for x in c]; g = E['gaze']; xc = E.get('cross', 0.0); o.rotation_euler = (-g[1], 0, g[0] + (.05 + xc if k == 'r' else -.05 - xc)); keep(o)
    # wool
    fb = M.fibre('wool', .62, .5)
    for k in 'rl':
        sd = 3 if k == 'r' else 8
        p, lock = W.along(hd.mous_path(k), hd.MOUS_R, int(2600 * fur), locks=19, seed=sd, span=(.55, 1.05), start=(0, .40), tight=.26, wave=.15, freq=3.0, twist=1.5, k=22)
        q_ = np.clip((np.abs(p[:, :, 0]) - .22) / .45, 0, 1); p[:, :, 1] += .036 * q_ * q_ * (3 - 2 * q_)
        c = W.shade(len(p), HAIR_D, HAIR_L, sd, lock)
        tipm = np.clip((np.abs(p[:, -1, 0]) - .72) / .25, 0, 1)[:, None]; c = c + (np.array(HAIR_T) - c) * tipm * .75
        keep(bl.strands('mous', p, .0082 * np.concatenate([np.linspace(.5, 1, 5), np.linspace(1, .18, 17)]), fb, c))
        b, lock = W.along(hd.brow_path(k), hd.BROW_R, int(900 * fur), locks=10, seed=sd + 20, span=(.30, .55), start=(0, .72), tight=.5, wave=.18, freq=4, twist=.8, k=12)
        keep(bl.strands('brow', b, .0078 * np.linspace(1, .25, 12), fb, W.shade(len(b), srgb('#2a2320'), srgb('#5a4f47'), sd, lock)))
    # the comb-over: one heroic wave from his right temple across the bald front, tucked down behind the other one;
    # thin combed lines behind it with the scalp showing between; a few hairs that won't lie down
    cs = np.array([.01, .06, .42]); rs = np.array([.625, .700, .600]) * 1.02
    wavep = S.catmull([(-.600, -.06, .470), (-.565, -.28, .700), (-.390, -.430, .890), (-.110, -.500, 1.000), (.170, -.470, 1.015), (.395, -.365, .925), (.540, -.225, .775), (.622, -.075, .610), (.655, .050, .480)], 8)
    p, lock = W.along(wavep, (.050, .085, .112, .118, .106, .088, .070, .055, .030), int(1500 * fur), locks=13, seed=77, span=(.55, 1.0), start=(0, .42), tight=.24, wave=.16, freq=2.6, twist=1.4, flat=.74, k=24)
    keep(bl.strands('wave', lidify(p, lift), .0078 * np.concatenate([np.linspace(.6, 1, 4), np.linspace(1, .22, 20)]), fb, W.shade(len(p), srgb('#4b423a'), srgb('#d6cbbb'), 78, lock, .25)))
    for j, (y0, e0, e1, wv, rr_) in enumerate(((-.40, 172, 12, .05, 1.1), (-.18, 175, 8, .05, 1.0), (.05, 178, 12, .05, 1.0), (.27, 176, 16, .05, .9))):
        pts = []
        for q, a in enumerate(np.linspace(e0, e1, 13)):
            an = np.radians(a); f = q / 12; yy = np.clip(y0 + .10 * f * f + wv * np.sin(f * 7.0 + j * 1.9), -.93, .9); k2 = np.sqrt(max(1 - yy * yy, .04))
            q3 = np.array([np.cos(an) * k2, yy, np.sin(an) * k2]); pts.append(cs + rs * q3 + q3 * .016)
        p, lock = W.along(np.array(pts), tuple(v * rr_ for v in (.026, .032, .032, .028, .022, .010)), 150, locks=5, seed=40 + j, span=(.7, 1.0), start=(0, .25), tight=.45, wave=.14, freq=2.5, flat=.60, k=20)
        keep(bl.strands('comb', lidify(p, lift), .0070 * np.linspace(1, .35, 20), fb, W.shade(len(p), srgb('#4b423a'), srgb('#bfb4a4'), 50 + j, lock)))
    rgf = np.random.default_rng(91); n = int(40 * max(fur, .5)); ti = rgf.uniform(.08, .56, n); pw = np.stack([np.interp(ti, np.linspace(0, 1, len(wavep)), wavep[:, c_]) for c_ in range(3)], 1); up_ = pw - cs; up_ /= np.linalg.norm(up_, axis=1, keepdims=True)
    tg_ = np.gradient(wavep, axis=0); tg_ /= np.linalg.norm(tg_, axis=1, keepdims=True); fl_ = np.stack([np.interp(ti, np.linspace(0, 1, len(wavep)), tg_[:, c_]) for c_ in range(3)], 1) + rgf.normal(size=(n, 3)) * .22; u_ = np.linspace(0, 1, 9)[None, :, None]; ln_ = rgf.uniform(.09, .17, n)[:, None, None]
    fly = pw[:, None] + up_[:, None] * (.078 + ln_ * u_ * .34 - ln_ * u_ ** 2 * .22) + fl_[:, None] * ln_ * u_ * 1.1; keep(bl.strands('flyaway', lidify(fly, lift), .0042 * np.linspace(1, .3, 9), fb, W.shade(n, srgb('#6a6057'), srgb('#d6cbbb'), 92)))
    # and three that have come loose over the forehead
    for j, (x0, dx, ln) in enumerate(((-.20, -.05, .20), (.02, .06, .26), (.22, .04, .17))):
        pts = S.catmull([(x0, -.50, .99), (x0 + dx * .5, -.600, .93), (x0 + dx, -.655, .86), (x0 + dx * 1.7, -.665, .97 - ln)], 6); p, lock = W.along(pts, (.010, .012, .010, .003), 9, locks=2, seed=60 + j, span=(.8, 1.0), start=(0, .1), tight=.5, wave=.2, freq=2, k=14); keep(bl.strands('loose', lidify(p, lift), .0062 * np.linspace(1, .3, 14), fb, W.shade(len(p), srgb('#5d534a'), srgb('#cfc4b4'), 61 + j, lock)))
    # bushy tufts behind the temples
    rng = np.random.default_rng(5); n = int(3000 * fur)
    sgn = rng.choice([-1, 1], n); th = np.clip(rng.normal(.30, .20, n), .02, .80); zz = rng.normal(.14, .13, n)
    d = np.stack([sgn * np.cos(th), np.sin(th), zz * .9], 1); d /= np.linalg.norm(d, axis=1, keepdims=True)
    base = np.array([.0, .05, .18]) + d * np.array([.725, .725, .60])
    flow = np.stack([sgn * .60, .75 + 0 * th, .35 + 0 * th], 1); flow /= np.linalg.norm(flow, axis=1, keepdims=True)
    ok = base[:, 1] > .10
    p = W.on_surface(base[ok], d[ok], flow[ok], .24, seed=6, lift=.42, curl=.30, spread=.20, k=10, jitter=.30)
    keep(bl.strands('tuft', p, .0078 * np.linspace(1, .4, 10), fb, W.shade(len(p), srgb('#5d534a'), srgb('#cfc4b4'), 7, None, 1.0)))
    # the back of his head: a full head of hair, combed down from the crown to the collar (he's only bald in front)
    n = 14000; u_ = rng.uniform(-1, 1, n); ph = rng.uniform(.12, np.pi - .12, n); dr = np.stack([np.cos(ph) * np.sqrt(1 - u_ ** 2), np.sin(ph) * np.sqrt(1 - u_ ** 2), u_], 1); cc = np.array([0, .06, .10]); dr = dr * [1, 1, 1.15]; dr /= np.linalg.norm(dr, axis=1, keepdims=True)
    q = (cc + dr * 1.35).astype(np.float32)
    for _ in range(50): q = q - (dr * np.clip(hd.f(q), -.05, .10)[:, None] * .85).astype(np.float32)
    ok = (q[:, 1] > .14 + .16 * np.clip(q[:, 2] - .45, 0, 1) + .45 * np.clip(-q[:, 2] - .05, 0, .6)) & (q[:, 2] > -.62) & (q[:, 2] < .80 - .22 * np.abs(q[:, 0]) + rng.normal(size=len(q)) * .06) & (np.abs(q[:, 0]) < .74 - .42 * np.clip(-q[:, 2], 0, 1)); q = q[ok]
    nn = S.grad(hd.f, q, .02); fl = np.stack([.10 * np.sign(q[:, 0]), .30 + 0 * q[:, 0], 0 * q[:, 0] - 1.0], 1); fl = fl - (fl * nn).sum(1, keepdims=True) * nn; fl /= np.maximum(np.linalg.norm(fl, axis=1, keepdims=True), 1e-6)
    p = W.on_surface(q, nn, fl, .15, seed=16, lift=.03, curl=.02, spread=.045, k=10, jitter=.20)
    keep(bl.strands('nape', p, .0082 * np.linspace(1, .45, 10), fb, W.shade(len(p), srgb('#85796b'), srgb('#d2c8b9'), 17, None, .6)))
    if min(E['low_r'], E['low_l']) > 1.0:                                # shut eyes: one dark curved line each
        lm = M.plain('lashline', srgb('#3a1c14'), .7)
        for k, c in FH.EYE.items():
            R_ = FH.EYE_R + .070; pts = [(c[0] + x, c[1] - math.sqrt(max(R_ ** 2 - x ** 2, 1e-4)), c[2] - .005 + .060 * (1 - (x / .17) ** 2)) for x in np.linspace(-.165, .165, 15)]; keep(bl.tube_mesh('lashline', pts, np.interp(np.linspace(0, 1, 15), [0, .3, .7, 1], [.005, .016, .016, .005]), lm, seg=10))
    if E.get('tear'):                                                    # one fat tear rolling down
        tm_, tt_ = M.new('tear'); M.out(tt_, M.principled(tt_, color=(.90, .96, 1.0), rough=.03, spec=.9, coat=1.0, trans=.45, ior=1.33, emit=(.75, .88, 1), emit_s=.38))
        c = FH.EYE['l'] + v3(.085, -.185, -.225); keep(bl.sculpt('tear', S.union(S.ellip(tuple(c), (.075, .055, .090)), S.cone(tuple(c + v3(0, .01, .02)), tuple(c + v3(-.02, .035, .150)), .055, .012), k=.03), c - .2, c + .25, .008, tm_))
    # inside the mouth
    w, mz, lowz, sk, my = hd.mouth
    if E['open'] > .12:
        tg = M.clay('tongue', color=srgb('#b4454c'), use_col=False, scale=1.2, rough=.32, sss=.3)
        keep(bl.sculpt('tongue', S.ellip((sk, my + .155, lowz + .075), (w * .48, .13, .050 + .02 * E['open'])), (-.6, -1, -1.3), (.6, 0, 0), .02, tg))
        tm = M.plain('teeth', srgb('#e9dfc8'), .28, coat=.5, sss=.2)
        keep(bl.sculpt('teeth', S.inter(S.box((sk, my + .115, mz + .035), (w * .74, .10, .052), .03), S.ellip((sk, my + .20, mz + .03), (w * .80, .21, .30))), (-.6, -1.1, -1.2), (.6, .1, .1), .014, tm))
        if E.get('grit'): keep(bl.sculpt('teeth', S.sub(S.inter(S.box((sk, my + .085, (mz + lowz) / 2 + .02), (w * .86, .10, (mz - lowz) * .5 + .03), .03), S.ellip((sk, my + .17, (mz + lowz) / 2 + .02), (w * .92, .22, .30))), S.box((sk, my - .02, (mz + lowz) / 2 + .02), (w, .05, .006), .004), k=.008), (-.7, -1.1, -1.2), (.7, .1, .1), .012, tm))
    return root, hd
