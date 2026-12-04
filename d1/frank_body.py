# Direction 1, the pilot's contestant: the body. A pouter pigeon of a man: all chest, no waist, thin legs, toes turned out.
# Units: feet on z = 0, facing -Y, top of the head about 3.3. Clothes are modelled in layers, sewn with visible stitches.
import numpy as np, bpy, math
from mathutils import Matrix
from jl import bl, sdf as S, mats as M, garment as G, hand as H, wool as W
from jl.sdf import srgb, v3
from . import frank, frank_head as FH


class HandStyle(H.Style):
    """Frank's hands: short, padded, well fed."""
    length = {'index': (.41, .27, .22), 'middle': (.45, .29, .23), 'ring': (.41, .28, .22), 'little': (.33, .21, .18)}
    radius = {'index': (.156, .142, .128, .114), 'middle': (.160, .146, .131, .116), 'ring': (.154, .140, .126, .112), 'little': (.138, .124, .112, .099)}
    thumb_rad = (.200, .165, .150, .122)
    plump = 1.12


LEAN = (.90, .44)                                                      # the hidden hand: upright, and along the forearm
CAND = ''                                                              # another way of crossing the fingers, for tests
CROSS = {'K': (dict(index=(8.5, -3, 3, 2, 4), middle=(-8.5, 17, 13.5, 6.5, -19)), -.405, -.038), 'G': (dict(index=(9, -3, 3, 2, 4), middle=(-9, 17, 13, 6, -21)), -.405, -.035), 'H': (dict(index=(7, -3, 4, 2, 3), middle=(-7, 17, 14, 7, -25)), -.40, -.055), 'E': (dict(index=(11, -3, 3, 2, 3), middle=(-10, 16, 13, 6, -19)), -.42, .02), 'F': (dict(index=(13, -4, 3, 2, 4), middle=(-11, 18, 13, 6, -22)), -.44, .03), 'A': (dict(index=(4, -3, 3, 2, 4), middle=(-8, 16, 14, 6, -24)), -.40, .00), 'B': (dict(index=(15, -3, 3, 2, 2), middle=(-14, 16, 10, 6, -8)), -.41, .01), 'C': (dict(index=(8, -3, 3, 2, 2), middle=(-6, 16, 16, 6, -32)), -.40, .02)}


def hand_for(pose, cand=''):
    """(pose, style). The hidden hand's middle finger wraps over the index, high up, tips touching."""
    soft = dict(nails=True, lines=True, creases=True, knuckle=.50, plump=1.14, flesh=.60)
    if pose != 'cross': return pose, HandStyle(**soft)
    cand = CAND or cand
    ps, xi, xm = CROSS[cand or 'A']
    return dict(H.P_CROSS, **ps), HandStyle(wrist=(.265, .25, -.42, .80), mcp=dict(index=(xi, .48, .02), middle=(xm, .55, .055), ring=(.21, .49, .04), little=(.39, .40, -.015)), radius=dict(HandStyle.radius, index=(.136, .124, .114, .104), middle=(.138, .126, .116, .106)), length=dict(HandStyle.length, index=(.47, .34, .31), middle=(.52, .35, .27)), **soft)


SUIT = dict(tweed_d='#2a3e4b', tweed_l='#607d8d', fleck='#e08a63', trousers_d='#2b2a2e', trousers_l='#56525a', vest='#1d6a5c', vest2='#5a2f72', coral='#e2644c', shirt='#f1ece0', thread='#d9cfb8', brass=(.82, .58, .26))


def materials():
    m = {}
    m['tweed'] = M.cloth('f_tweed', srgb(SUIT['tweed_d']), srgb(SUIT['tweed_l']), uvscale=62, kind='herringbone', fleck=srgb(SUIT['fleck']), width=7, flecks=.45, bumps=.42)
    m['trs'] = M.cloth('f_trs', srgb(SUIT['trousers_d']), srgb(SUIT['trousers_l']), uvscale=44, kind='twill', flecks=0)
    m['shirt'] = M.cloth('f_shirt', srgb(SUIT['shirt']), srgb('#e9e2d4'), uvscale=230, kind='plain', flecks=0, sheen=.1, bumps=.15)
    m['coral'] = M.felt('f_coral', srgb(SUIT['coral']), scale=1.6)
    m['thread'] = M.plain('f_thread', srgb(SUIT['thread']), .8, sheen=.4)
    m['brass'] = M.metal('f_brass', SUIT['brass'], .20)
    m['shoe'] = M.leather('f_shoe', srgb('#2a0f0a'), .16, 2.2, worn=srgb('#5a2416'))
    m['sole'] = M.plain('f_sole', srgb('#2a1a10'), .7)
    m['satin'] = satin('f_satin', srgb('#d7a52a'))
    m['vest'] = shot_silk('f_vest', srgb(SUIT['vest']), srgb(SUIT['vest2']))
    m['skin'] = M.clay('f_skin', scale=1.0, sss=.18, rough=.60, sss_s=.035, prints=.14, lumps=.30)
    m['hskin'] = M.clay('f_hskin', scale=1.4, sss=.18, rough=.60, sss_s=.035, prints=.20, lumps=.28)
    m['nail'] = M.plain('f_nail', srgb('#dfa88c'), .50, sss=.3)
    m['fz'] = M.fibre('f_fz', .9, .5)
    m['button'] = M.plain('f_button', srgb('#3a2013'), .25, coat=.6)
    return m


def satin(name, color):
    m, t = M.new(name); co = M.coord(t)
    n = M.noise(t, co, 40, 3, .6)
    b = M.bump(t, n, .12, .004)
    M.out(t, M.principled(t, color=color, rough=.32, spec=.5, sheen=.6, sheen_rough=.25, aniso=.6, normal=b)); return m


def shot_silk(name, a, b):
    """Two thread colours: which one you see depends on the angle."""
    m, t = M.new(name); co = M.coord(t)
    lw = M.nd(t, 'ShaderNodeLayerWeight', {'Blend': .55})
    n = M.noise(t, co, 5, 3, .6)
    f = M.mth(t, 'ADD', lw.outputs['Facing'], M.mth(t, 'MULTIPLY', M.mth(t, 'SUBTRACT', n.outputs[0], .5), .55), clamp=True)
    base = M.mixc(t, M.maprange(t, f, .12, .62).outputs[0], a, b)
    uv = M.attr(t, 'uv2', 'Vector'); sp = M.nd(t, 'ShaderNodeSeparateXYZ', {0: uv})
    w = M.mth(t, 'MULTIPLY', M.mth(t, 'SINE', M.mth(t, 'MULTIPLY', sp.outputs[0], 640)), M.mth(t, 'SINE', M.mth(t, 'MULTIPLY', sp.outputs[1], 640)))
    bm = M.bump(t, w, .08, .003)
    M.out(t, M.principled(t, color=base, rough=.38, spec=.5, sheen=.7, sheen_rough=.3, sheen_tint=(.8, .9, .85), normal=bm)); return m


# ------------------------------------------------------------------------------------------------ the figure under the clothes
def body():
    f = S.ellip((0, -.19, 1.665), (.600, .570, .455))
    f = S.union(f, S.ellip((0, .13, 1.70), (.500, .340, .400)), k=.22)
    f = S.union(f, S.ellip((0, .00, 1.13), (.345, .315, .34)), k=.26)
    f = S.union(f, S.ellip((0, .07, .93), (.375, .350, .24)), k=.20)
    for s in (-1, 1):
        f = S.union(f, S.sphere((s * .42, .03, 1.86), .20), k=.20)
    return f


def cyl_uv(r=.5):
    return lambda P, N: np.stack([np.arctan2(P[:, 0], -P[:, 1]) * r, P[:, 2]], 1)


def extr(poly, y0, y1, r=0.0):
    poly = np.asarray(poly, float)

    def f(P):
        d = G.polydist(P[:, [0, 2]].astype(float), poly).astype(np.float32)
        e = np.abs(P[:, 1] - (y0 + y1) / 2) - (y1 - y0) / 2
        q = np.stack([d, e], 1)
        return np.minimum(q.max(1), 0) + np.sqrt((np.maximum(q, 0) ** 2).sum(1)) - np.float32(r)
    return f


def sym(half):
    """Outline given for x >= 0 from top to bottom -> the closed shape."""
    h = np.asarray(half, float)
    return np.vstack([h, (h * [-1, 1])[::-1]])


OPEN = sym([(.205, 2.16), (.185, 1.86), (.135, 1.60), (.052, 1.345), (.012, 1.285), (.012, 1.215), (.075, 1.06), (.20, .84), (.36, .60), (.36, .50)])
LAPEL = [(.020, 1.285), (.075, 1.375), (.145, 1.60), (.190, 1.83), (.205, 1.99), (.270, 1.975), (.315, 1.925), (.285, 1.868), (.440, 1.845), (.405, 1.72), (.300, 1.52), (.160, 1.365), (.060, 1.290)]


def build(E, pose='oath', root=None, fur=1.0, hs=.375, hs_l=.45, detail=1.0, headrot=(-7, 0, 4), gaze=None, face_mirror=(.75, .66, .15), mirror_at=None, lift=0.0):
    """The whole man. Returns the root empty and the places other things need (the crossed hand, the pin)."""
    m = materials(); root = root or bl.empty('frank'); info = {}

    def keep(o, p=root):
        o.parent = p; return o
    b = body(); d = 1 / detail
    # jacket
    skirt = S.move(S.scale3(S.cone((0, 0, .60), (0, 0, 1.15), .455, .365), (1.0, .95, 1)), (0, .05, 0))
    jo = S.union(S.grow(b, .058), S.inter(skirt, S.halfspace((0, 0, 1), 1.22)), k=.12)

    def hem(P):
        a = np.arctan2(P[:, 0], -P[:, 1]); return -(P[:, 2] - (.745 + .018 * np.sin(a * 3 + .6) + .012 * np.sin(a * 7)))
    cut = extr(OPEN, -1.4, .12)
    jacket = S.smax
    nh = S.cone((0, .03, 1.95), (0, .04, 2.5), .285, .30)
    jf = lambda P: S.smax(S.smax(S.smax(jo(P), hem(P).astype(np.float32), .025), -cut(P), .030), -nh(P), .03)
    inner = S.grow(b, .012)
    jf2 = lambda P: S.smax(jf(P), -np.maximum(inner(P), P[:, 2] - np.float32(1.05)), .01)             # hollow below the waist? keep the chest solid
    but = v3(0, -.60, 1.25)

    def jfold(P, N):
        # strain lines running from the one button, a break at the waist, soft drape at the back
        dx = P - but; r = np.sqrt(dx[:, 0] ** 2 + dx[:, 2] ** 2); a = np.arctan2(dx[:, 2], np.abs(dx[:, 0]))
        front = np.clip(-P[:, 1] / .25, 0, 1)
        o = .016 * front * np.exp(-((r - .22) / .20) ** 2) * np.sin(a * 9 + 1.2 * np.sin(r * 8)) * (P[:, 2] < 1.9)
        back = np.clip(P[:, 1] / .25, 0, 1); w = np.exp(-((P[:, 2] - 1.12) / .16) ** 2)
        o = o + .020 * back * w * np.sin(P[:, 2] * 44 + 3.0 * S.vnoise(P * 2.2, 5)) * (.6 + .4 * S.vnoise(P * 3, 6))
        sk = np.clip((1.02 - P[:, 2]) / .3, 0, 1); an = np.arctan2(P[:, 0], -P[:, 1])
        o = o + .020 * sk * np.sin(an * 8 + 1.5 * np.sin(an * 3 + 1)) + S.fbm(P * 3.0, 3, 12) * .012
        return o
    J = bl.sculpt('jacket', jf, (-.95, -.95, .55), (.95, .85, 2.30), .0135 * d, m['tweed'], disp=jfold, uv=cyl_uv(.52), keep=True); keep(J[0])
    # lapels, pockets
    thread_pts = []

    def panel(name, poly, mat, offset=.004, thick=.030, swell=.0, h=.012, uvs=1.0, stitch=None, fn=jo, start=-1.2, dirn=(0, 1, 0), rotuv=0.0, seed=0):
        V, Q, xz, drop = G.conform(fn, poly, dirn=dirn, start=start, offset=offset, thick=thick, h=h * d, swell=swell)
        c, s = np.cos(rotuv), np.sin(rotuv); uv = np.stack([xz[:, 0] * c - xz[:, 1] * s, xz[:, 0] * s + xz[:, 1] * c], 1) * uvs
        ob = bl.make_mesh(name, V, Q, mat, uv=uv); keep(ob)
        if stitch is not None:
            p, n = drop(stitch); p = p + n * (offset + thick + swell * .6 + .002); thread_pts.extend(G.stitches(p, n, .042, .030, .0065, seed=seed))
        return drop

    def inset(poly, r):
        """points just inside an outline"""
        P = G.smooth_poly(poly, 10); g = np.stack([G.polydist(P + [1e-3, 0], np.array(poly, float)) - G.polydist(P - [1e-3, 0], np.array(poly, float)), G.polydist(P + [0, 1e-3], np.array(poly, float)) - G.polydist(P - [0, 1e-3], np.array(poly, float))], 1)
        g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
        sd = G.polydist(P, np.array(poly, float)); return P - g * (sd + r)[:, None]
    for s in (-1, 1):
        lap = np.array(LAPEL) * [s, 1] + [0, .012 * s]
        lap = lap if s < 0 else lap
        pd = G.conform(S.grow(jo, .030), [(-.05, 1.9), (.05, 1.9), (.05, 2.0), (-.05, 2.0)], start=-1.2, h=.05)[3]
        kn = np.array(LAPEL[4:] + LAPEL[:1]) * [s, 1] + [0, .012 * s]; lk = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(kn, axis=0), axis=1))]); ed = np.stack([np.interp(np.linspace(0, lk[-1], 90), lk, kn[:, q]) for q in (0, 1)], 1); pe, ne = pd(ed); keep(bl.tube_mesh('pipe', (pe + ne * .004)[:78], .011, m['coral'], seg=10))
        outer = np.array([(.290, 1.97), (.318, 1.925), (.300, 1.885), (.420, 1.835), (.385, 1.72), (.290, 1.54), (.165, 1.395)]) * [s, 1]
        panel('lapel', lap, m['tweed'], offset=.012, thick=.034, swell=.026, rotuv=s * .9, stitch=G.smooth_poly(outer * [.955, 1] + [0, .004], 8, False), seed=3 + s)
    # flaps on the hips, a welt on the chest with a square peeking out
    for s in (-1, 1):
        fl = np.array([(.190, 1.010), (.365, 1.000), (.375, .905), (.350, .885), (.205, .892), (.188, .910)]) * [s, 1]
        panel('flap', fl, m['tweed'], offset=.010, thick=.028, rotuv=.1 * s, stitch=inset(fl, .020)[:40], seed=9 + s)
    sq = [(.250, 1.668), (.268, 1.775), (.305, 1.722), (.335, 1.800), (.372, 1.728), (.405, 1.772), (.402, 1.672)]
    panel('square', sq, m['coral'], offset=.010, thick=.034, h=.009)
    panel('welt', [(.236, 1.690), (.418, 1.700), (.424, 1.640), (.238, 1.628)], m['tweed'], offset=.030, thick=.028, rotuv=.5)
    # collar at the back of the neck
    col = S.catmull([(-.255, -.245, 1.995), (-.335, -.02, 2.060), (-.235, .235, 2.125), (0, .315, 2.145), (.235, .235, 2.125), (.335, -.02, 2.060), (.255, -.245, 1.995)], 6)
    cf = S.tube(col, .058); cL = G.Limb(col, [.05] * len(col), smooth=0)
    keep(bl.sculpt('collar', S.disp(cf, lambda P: 0 * P[:, 0]), (-.5, -.45, 1.85), (.5, .5, 2.3), .012 * d, m['tweed'], uv=cL.uv))
    # the one button, and cuff and waistcoat buttons
    def button(p, n, r=.040, mat=None, name='button'):
        o = bl.lathe(name, [(.001, .012), (r * .55, .012), (r * .72, .018), (r * .95, .016), (r, .004), (r * .9, -.008), (.001, -.008)][::-1], mat or m['button'], seg=40)
        o.rotation_euler = Matrix(S.frame(n).tolist()).to_euler(); o.location = [float(x) for x in (p + n * .010)]; keep(o)
        for q in range(2):
            a = q * np.pi / 2 + .4; R = S.frame(n); dx = R @ np.array([np.cos(a), np.sin(a), 0]) * r * .34
            keep(bl.tube_mesh('th', [p + n * .012 - dx, p + n * .034, p + n * .012 + dx], r * .10, m['thread'], seg=8))
    dropj = G.conform(jo, [(-.05, 1.2), (.05, 1.2), (.05, 1.3), (-.05, 1.3)], start=-1.2, h=.04)[3]
    p, n = dropj([(.030, 1.248)]); button(p[0] + n[0] * .016, n[0], .052)
    # waistcoat
    vf0 = S.grow(b, .026)
    vop = sym([(.150, 2.2), (.135, 1.90), (.004, 1.640), (.004, 1.60)])
    vcut = extr(vop, -1.4, .1); vbot = extr(sym([(.004, .985), (.020, .965), (.115, .900), (.60, 1.04), (.60, .4)]), -1.4, 1.4)
    vf = lambda P: S.smax(S.smax(S.smax(S.smax(vf0(P), -vcut(P), .02), -vbot(P), .02), P[:, 1] - np.float32(.1), .02), np.maximum(np.abs(P[:, 0]) - np.float32(.36), P[:, 2] - np.float32(1.985)), .02)
    keep(bl.sculpt('vest', vf, (-.7, -.85, .85), (.7, .3, 2.1), .013 * d, m['vest'], uv=cyl_uv(.55),
                   disp=lambda P, N: .010 * np.sin(P[:, 2] * 46 + 2.5 * np.abs(P[:, 0]) * 8) * np.exp(-(P[:, 0] / .16) ** 2) * (P[:, 2] < 1.6) + S.fbm(P * 4, 2, 4) * .006))
    dropv = G.conform(vf0, [(-.05, 1.2), (.05, 1.2), (.05, 1.3), (-.05, 1.3)], start=-1.2, h=.04)[3]
    for z in (1.565, 1.455, 1.345):
        p, n = dropv([(.004, z)]); button(p[0] + n[0] * .004, n[0], .034, m['brass'])
    # watch chain: links from the middle button round to the pocket
    pa, na = dropv([(.02, 1.335)]); pb, nb = dropv([(-.175, 1.215)])
    ch = []
    for t in np.linspace(0, 1, 60):
        x = .02 + (-.195) * t; z = 1.335 - .120 * t - .075 * np.sin(np.pi * t); q, nq = dropv([(x, z)]); ch.append(q[0] + nq[0] * .030)
    ch = np.array(ch); Lc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ch, axis=0), axis=1))]); nl = int(Lc[-1] / .022)
    for i in range(nl):
        s0 = (i + .5) / nl * Lc[-1]; c = np.array([np.interp(s0, Lc, ch[:, k]) for k in range(3)]); t2 = np.array([np.interp(min(s0 + .01, Lc[-1]), Lc, ch[:, k]) for k in range(3)]) - c
        T = t2 / max(np.linalg.norm(t2), 1e-9); up = np.array([0, -1, 0]) if i % 2 else np.cross(T, (0, -1, 0)); up = up - (up @ T) * T; up /= np.linalg.norm(up); sd = np.cross(T, up)
        ring = [c + T * .0155 * np.cos(a) + up * .0095 * np.sin(a) for a in np.linspace(0, 2 * np.pi, 18, endpoint=False)]
        keep(bl.tube_mesh('link', ring, .0038, m['brass'], seg=6, closed=True)); _ = sd
    # shirt front, wing collar, bow tie
    sf = lambda P: S.smax(S.smax(S.grow(b, .010)(P), P[:, 1] - np.float32(.1), .02), np.abs(P[:, 0]) - np.float32(.30), .02)
    keep(bl.sculpt('shirt', sf, (-.45, -.85, 1.3), (.45, .2, 2.15), .016 * d, m['shirt'], uv=cyl_uv(.5)))
    dropb = G.conform(S.grow(b, .010), [(-.05, 1.9), (.05, 1.9), (.05, 2.0), (-.05, 2.0)], start=-1.2, h=.05)[3]
    neck = S.sub(S.cone((0, -.02, 2.00), (0, .03, 2.235), .325, .300), S.cone((0, -.02, 1.9), (0, .03, 2.4), .300, .275), k=.01)
    neck = S.sub(neck, S.tube([(0, -.40, 1.98), (0, -.36, 2.12), (0, -.34, 2.26)], .0035), k=.010)                 # a stitched seam, closed
    keep(bl.sculpt('wcollar', S.grow(neck, .006), (-.45, -.48, 1.95), (.45, .45, 2.32), .010 * d, m['shirt'], uv=cyl_uv(.3)))
    keep(bl.lathe('band', [(.262, 1.92), (.272, 2.06), (.270, 2.20), (.262, 2.22)], m['shirt'], seg=72, loc=(0, .0, 0)))
    for s in (-1, 1):                                             # the folded wings
        tri = [(s * .022, 2.165), (s * .200, 2.200), (s * .150, 2.105), (s * .070, 2.050)]
        nc = S.cone((0, -.02, 1.95), (0, .03, 2.30), .334, .306)
        V, Q, xz, _ = G.conform(nc, tri, start=-1.2, offset=.006, thick=.022, h=.008 * d)
        keep(bl.make_mesh('wing', V, Q, m['shirt'], uv=xz))
    p0, n0 = dropb([(0, 2.000)]); c0 = p0[0] + n0[0] * .035; R0 = S.frame(n0[0], (1, 0, 0)); R0 = np.stack([R0[:, 0], R0[:, 2] * -1, R0[:, 1]], 1)
    bt = S.box((0, 0, 0), (.048, .050, .056), .035)
    for s in (-1, 1):
        lobe = S.move(S.scale3(S.sphere((0, 0, 0), .112), (1.20, .42, .88)), (s * .165, .015, .004), S.euler(0, s * 6, s * 10))
        lobe = S.union(lobe, S.move(S.box((0, 0, 0), (.014, .036, .098), .014), (s * .275, .030, .006), S.euler(0, s * 4, s * 14)), k=.07)
        bt = S.union(bt, lobe, k=.022)
    bt = S.disp(bt, lambda P: .012 * np.sin(np.arctan2(P[:, 2] - .004, np.abs(P[:, 0]) + .02) * 9) * np.clip((np.abs(P[:, 0]) - .03) / .06, 0, 1) * np.clip((.25 - np.abs(P[:, 0])) / .12, 0, 1))
    o = bl.sculpt('bow', bt, (-.4, -.2, -.2), (.4, .2, .2), .0085 * d, m['coral']); o.matrix_world = Matrix.Translation([float(x) for x in c0]) @ Matrix(R0.tolist()).to_4x4() @ Matrix.Rotation(math.radians(-5), 4, 'Y'); keep(o)
    # ---------------------------------------------------------------- arms
    sh = np.array([.520, .06, 1.90])
    back_l = [(.79, .10, 1.56), (.885, .24, 1.20), (.69, .62, .95), (.42, .84, 1.05)]
    back_lo = [(.79, .10, 1.56), (.93, .30, 1.04), (.80, .72, .78), (.56, .95, .82)]
    P = {'oathlow': dict(l=back_lo, r=[(-.84, .0, 1.66), (-1.08, -.10, 1.42), (-1.130, -.15, 1.78), (-1.150, -.18, 2.10)]), 'behind': dict(l=back_l, r=[(-.80, .14, 1.58), (-.95, .28, 1.22), (-.50, .68, 1.19), (-.02, .88, 1.255)]),
         'oath': dict(l=back_l, r=[(-.84, .0, 1.66), (-1.08, -.10, 1.42), (-1.130, -.15, 1.78), (-1.150, -.18, 2.10)]),
         'oath2': dict(l=back_l, r=[(-.81, .0, 1.61), (-.99, -.15, 1.35), (-.905, -.28, 1.72), (-.845, -.36, 2.03)]),
         'both': dict(l=[(.80, .0, 1.60), (.95, -.18, 1.28), (.82, -.50, 1.27), (.69, -.78, 1.36)], r=[(-.80, .0, 1.60), (-.95, -.18, 1.26), (-.83, -.52, 1.24), (-.71, -.80, 1.32)]),
         'press': dict(l=back_l, r=[(-.84, .0, 2.06), (-1.06, -.10, 2.36), (-.86, -.16, 2.92), (-.64, -.18, 3.24)]),
         'heart': dict(l=back_l, r=[(-.80, .02, 1.52), (-.92, -.34, 1.28), (-.60, -.74, 1.36), (-.33, -.86, 1.50)])}[pose]
    HANDS = {'behind': (('l', 1, 'cross', None, face_mirror, 50), ('r', -1, 'grip', None, (.10, -1, .10), 12)),
             'oath': (('l', 1, 'cross', None, face_mirror, 50), ('r', -1, 'oath', (.10, -.06, 1), (.06, -1, -.05), 0)),
             'oathlow': (('l', 1, 'cross', None, face_mirror, 50), ('r', -1, 'oath', (.10, -.06, 1), (.06, -1, -.05), 0)),
             'oath2': (('l', 1, 'cross', None, face_mirror, 50), ('r', -1, 'oath_o', (.06, -.06, 1), (.10, -1, -.05), 0)),
             'both': (('l', 1, 'open', (.22, -.55, .80), (-.22, -.66, .60), 0), ('r', -1, 'open', (-.22, -.55, .80), (.22, -.66, .60), 0)),
             'press': (('l', 1, 'cross', None, face_mirror, 50), ('r', -1, 'rest', (.88, -.05, .34), (.36, -.10, -.92), 0)),
             'heart': (('l', 1, 'cross', None, face_mirror, 50), ('r', -1, 'heart', (.80, .02, .60), (.1, 1, .25), 0))}[pose]
    for k, sx in (('l', 1), ('r', -1)):
        pts = [tuple(sh * [sx, 1, 1])] + P[k]; rad = [.195, .200, .185, .165, .148]
        # a real elbow: straight bones, a tight bend
        e_i = 2; a_, e__, b_ = np.array(pts[e_i - 1]), np.array(pts[e_i]), np.array(pts[e_i + 1])
        lp = pts[:e_i] + [tuple(a_ + (e__ - a_) * .72)] + [tuple(e__)] + [tuple(e__ + (b_ - e__) * .26)] + pts[e_i + 1:]; lr = rad[:e_i] + [.186, .190, .176] + rad[e_i + 1:]
        L = G.Limb(lp, lr, smooth=5, k=.025); info['limb_' + k] = L; info['elbow_' + k] = (e__, a_, b_)
        s_el = np.linalg.norm(np.array(pts[1]) - pts[0]) + np.linalg.norm(np.array(pts[2]) - pts[1])
        inner = np.array([-sx * .55, .75, -.10]); ef = G.elbow_folds(L, s_el, inner, amp=.034, width=.24, n=5, seed=2 if sx > 0 else 5)
        ef2 = G.elbow_folds(L, L.L[-1] * .10, np.array([-sx * .4, -.6, -.6]), amp=.020, width=.22, n=4, seed=7); sof = G.soft_folds(L, .010, seed=11 if sx > 0 else 13)

        def fold(Pp, N, ef=ef, ef2=ef2, sof=sof):
            return ef(Pp, N) + ef2(Pp, N) + sof(Pp, N)
        # an open end where the cuff is
        T = np.array(pts[-1]) - np.array(pts[-2]); T /= np.linalg.norm(T); e = np.array(pts[-1]) + T * .02
        bore = S.cone(tuple(e - T * .025), tuple(e + T * .2), .116, .122)
        near = S.sphere(tuple(e), .42)
        def fcut(Pp, L=L, T=T.astype(np.float32), e=e.astype(np.float32), bore=bore, near=near):
            plane = np.where(near(Pp) < 0, (Pp - e) @ T, np.float32(-1.0))       # cut only near the wrist
            return S.smax(S.smax(L.f(Pp), plane.astype(np.float32), .020), -bore(Pp), .012)
        lo_ = np.minimum((L.P - L.R[:, None]).min(0) - .08, (-1.35, -.35, .85)) if pose not in ('behind', 'oath') else np.array((-1.35, -.35, .85)); hi_ = np.maximum((L.P + L.R[:, None]).max(0) + .08, (1.35, 1.25, 2.25)) if pose not in ('behind', 'oath') else np.array((1.35, 1.25, 2.25))
        A = bl.sculpt('sleeve_' + k, fcut, tuple(lo_), tuple(hi_), .0135 * d, m['tweed'], disp=fold, uv=L.uv, keep=True); keep(A[0])
        info['sleeve_' + k] = A
        e__, a_, b_ = info['elbow_' + k]; od = 2 * e__ - a_ - b_; od = od / np.linalg.norm(od); ax = (b_ - a_) / np.linalg.norm(b_ - a_); sd = np.cross(od, ax); pc = e__ + od * .165
        patch = S.inter(S.grow(L.f, .012), S.move(S.scale3(S.sphere((0, 0, 0), 1.0), (.105, .165, .16)), tuple(pc), np.stack([sd, ax, od], 1).astype(np.float32)), k=.012)
        keep(bl.sculpt('patch', patch, pc - .30, pc + .30, .010 * d, M.felt('suede' + k, srgb('#38231a'), scale=2.5), disp=lambda Pp, N, fold=fold: fold(Pp, N)))
        for q in range(3 if k == 'r' else 0):                         # cuff buttons on the outside
            c = L.at(L.L[-1] - .07 - .055 * q); nn = S.grad(L.f, (c + np.array([sx * .2, .16, -.22])).reshape(1, 3).astype(np.float32), .01)[0]
            pp = c + nn * .168; button(pp, nn, .022, m['brass'])
    # hands
    from jl.skin import skin_paint, clay_disp
    crossing = 'l'; info['hands'] = HANDS
    for k, sx, pose_h, ydir, face, up in HANDS:
        L = info['limb_' + k]; wr = np.array(L.P[-1]); frm = np.array(L.P[-1]) - np.array(L.P[-6]); frm /= np.linalg.norm(frm)
        ps_, hst = hand_for(pose_h, 'F'); z = np.array([0, 0, 1.0]); ang = np.radians(up)
        Y = frm * np.cos(ang) + (z - (z @ frm) * frm) / np.linalg.norm(z - (z @ frm) * frm) * np.sin(ang); Y /= np.linalg.norm(Y)
        if mirror_at is not None and pose_h == 'cross':             # the palm looks straight at the mirror, the hand stands upright in it
            face = np.asarray(mirror_at, float) - (wr + np.array([0, .02, .24])); face /= np.linalg.norm(face); y_ = z - (z @ face) * face; y_ /= np.linalg.norm(y_); fp_ = frm - (frm @ face) * face; fp_ /= np.linalg.norm(fp_); ydir = y_ * LEAN[0] + fp_ * LEAN[1]
        if ydir is not None:
            Y = np.asarray(ydir, float); Y /= np.linalg.norm(Y)
        bent = pose_h == 'cross' or float(frm @ Y) < .85; hst.wrist = (.265, .25, -.42, .80) if bent else hst.wrist; hd = H.Hand(ps_, hst); hsc = hs_l if pose_h == 'cross' else hs; wk = hsc / .47
        fc = np.asarray(face, float); fc = fc - (fc @ Y) * Y; fc /= np.linalg.norm(fc); X = np.cross(Y, -fc); R = np.stack([X, Y, -fc], 1)
        Mx = Matrix(R.tolist()).to_4x4()
        if sx > 0:
            Mx = Mx @ Matrix.Diagonal((-1, 1, 1, 1))
        Mx = Matrix.Translation([float(a) for a in wr]) @ Mx @ Matrix.Scale(hs_l if pose_h == 'cross' else hs, 4) @ Matrix.Translation((0, .56, 0))
        hf_ = hd.f
        if bent:
            iv_ = np.array(Mx.inverted()); hy_ = Y / np.linalg.norm(Y); wp_ = [wr + hy_ * .150 * wk, wr + hy_ * .060 * wk - frm * .004, wr + hy_ * .006 - frm * .040, wr - frm * .13]; lp_ = [tuple((iv_ @ np.append(q_, 1.0))[:3]) for q_ in wp_]; hf_ = S.union(hd.f, S.tube(S.catmull(lp_, 6), np.interp(np.linspace(0, 1, len(S.catmull(lp_, 6))), [0, .5, 1], np.array([.262, .245, .205]) * (1.0 if pose_h == 'cross' else 1.10))), k=.12)
        o = bl.sculpt('hand_' + k, hf_, (-1.35, -1.25, -1.05), (1.15, 1.85, .75), .016 * d, m['hskin'], disp=clay_disp, paint=skin_paint(hd)); o.matrix_world = Mx; keep(o)
        for nf, zc in zip(hd.nails, hd.nail_c):
            q = bl.sculpt('nail', nf, np.array(zc) - .16, np.array(zc) + .16, .010, m['nail']); q.matrix_world = Mx; keep(q)
        from jl.skin import ring_mesh
        if bent:
            o = bl.lathe('cuff', [(.104, -.050), (.119, -.034), (.125, .000), (.129, .020), (.131, .034), (.131, .072), (.126, .086), (.118, .090), (.110, .082), (.107, .050), (.104, -.050)], m['shirt'], seg=96); o.matrix_world = Matrix.Translation([float(a) for a in wr + frm * .004]) @ Matrix(S.frame(frm).tolist()).to_4x4(); keep(o)
        else:
            V, Q, uv = ring_mesh(.366, .360, -.40, -.78, .026, 1.0 + sx); o = bl.make_mesh('cuff', V, Q, m['shirt'], uv=uv); o.matrix_world = Mx; keep(o)
        info['hand_' + k] = Mx
    # ---------------------------------------------------------------- legs, spats, shoes
    for sx in (-1, 1):
        fwd = -.10 if sx > 0 else .05; toe = 34 * sx; kx = .235 + .02 * sx
        pts = [(sx * .205, .06, .98), (sx * .235, .05, .62), (sx * kx, .02 + fwd * .5, .34), (sx * .225, .03 + fwd, .115)]
        L = G.Limb(pts, [.190, .152, .132, .134], smooth=8, k=.03)
        ef = G.elbow_folds(L, .60, np.array([0, 1, 0]), amp=.018, width=.20, n=4, seed=3 + sx); br = G.elbow_folds(L, L.L[-1] - .10, np.array([0, -1.0, 0]), amp=.026, width=.13, n=4, seed=8 + sx); sof = G.soft_folds(L, .009, seed=21 + sx)

        def lf(Pp, N, ef=ef, br=br, sof=sof, L=L):
            s, a, r = L.param(Pp); crease = .012 * np.exp(-((((Pp[:, 0] - sx * .23)) / .035) ** 2)) * (Pp[:, 1] < 0)
            return ef(Pp, N) + br(Pp, N) + sof(Pp, N) + crease
        keep(bl.sculpt('leg', lambda Pp, L=L: S.smax(L.f(Pp), np.float32(.205) - Pp[:, 2], .02), (-.6, -.5, -.02), (.6, .5, 1.2), .0135 * d, m['trs'], disp=lf, uv=L.uv))
        # shoe: built straight, then turned out
        f0 = S.union(S.ellip((0, -.16, .085), (.118, .235, .090)), S.ellip((0, .02, .10), (.105, .150, .110)), S.ellip((0, -.285, .085), (.112, .125, .082)), k=.07)
        f0 = S.inter(f0, S.halfspace((0, 0, -1), -.030), k=.01)
        R = S.euler(0, 0, toe); base = (sx * .225, .03 + fwd, 0)
        up_ = S.sub(f0, S.tube([(-.10, -.225, .13), (0, -.245, .172), (.10, -.225, .13)], .004), k=.016)
        keep(bl.sculpt('shoe', S.move(up_, base, R), (-.7, -.75, -.02), (.7, .4, .35), .0095 * d, m['shoe']))
        sole = S.inter(S.grow(f0, .012), S.box((0, -.12, .022), (.2, .4, .022), .008)); heel = S.box((0, .085, .03), (.085, .07, .03), .012)
        keep(bl.sculpt('sole', S.move(S.union(sole, heel), base, R), (-.7, -.75, -.02), (.7, .4, .2), .011 * d, m['sole']))
        sp = S.inter(S.grow(S.union(f0, S.cone((0, .02, .10), (0, .01, .30), .112, .094), k=.06), .012), S.box((0, -.005, .165), (.2, .185, .125), .03), k=.02)
        keep(bl.sculpt('spat', S.move(sp, base, R), (-.7, -.6, .0), (.7, .4, .4), .010 * d, m['coral']))
        for q in range(3):
            pl = R @ np.array([sx * .118, -.06 + .012 * q, .085 + .058 * q]) + np.array(base); nn = R @ np.array([sx * 1.0, 0, .1]); nn /= np.linalg.norm(nn); button(pl + nn * .022, nn, .016, m['brass'])
    # ---------------------------------------------------------------- head
    hr, hdobj = frank.head(E, h=.0165 * d, skin=m['skin'], fur=fur, lift=lift)
    hr.location = (0, -.015, 2.79); hr.scale = (.56,) * 3; hr.rotation_euler = [math.radians(a) for a in headrot]; hr.parent = root
    info['head'] = hr
    # a satin rosette pinned on his chest
    p, n = dropj([(-.285, 1.665)]); ros(p[0] + n[0] * .080, n[0], m, keep)
    info['pin'] = p[0]
    # loose fibres on the tweed, and the stitches
    for nm, (ob, V, Q, N, c) in (('j', J), ('sl', info['sleeve_l']), ('sr', info['sleeve_r'])):
        cols = np.tile(np.array(srgb('#6f8796')), (len(V), 1))
        Vd = np.empty(len(ob.data.vertices) * 3, np.float32); ob.data.vertices.foreach_get('co', Vd); Vd = Vd.reshape(-1, 3)
        keep(bl.fuzz('fz' + nm, Vd, Q, int((16000 if nm == 'j' else 9000) * fur), .034, .0011, m['fz'], cols, seed=31, lift=.5, curl=.9, col_jitter=.12))
    stitch_mesh(thread_pts, .0068, m['thread'], keep)
    return root, info


def stitch_mesh(arcs, rad, mat, keep):
    if not arcs:
        return
    Vs, Qs, off = [], [], 0; seg = 7
    th = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    for a, mid, b in arcs:
        c = S.bez(a, 2 * mid - (a + b) / 2, b, n=6); T = np.gradient(c, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
        u = np.cross(T[0], (.3, .2, .93)); u /= np.linalg.norm(u); w = np.cross(T[0], u)
        r = rad * np.array([.6, .95, 1, 1, .95, .6])
        V = c[:, None] + r[:, None, None] * (np.cos(th)[None, :, None] * u + np.sin(th)[None, :, None] * w)
        Vs.append(V.reshape(-1, 3))
        for i in range(5):
            k = off + i * seg + np.arange(seg); k2 = off + i * seg + (np.arange(seg) + 1) % seg
            Qs.append(np.stack([k, k2, k2 + seg, k + seg], 1))
        off += 6 * seg
    keep(bl.make_mesh('stitches', np.concatenate(Vs), np.concatenate(Qs), mat))


def ros(p, n, m, keep, r=.262):
    """A prize rosette: two pleated rings, a button centre, two tails."""
    R = S.frame(n, (1, 0, 0)); Mx = Matrix.Translation([float(x) for x in p]) @ Matrix(R.tolist()).to_4x4()

    def disc(r0, r1, z, amp, pl, name):
        a = np.linspace(0, 2 * np.pi, pl * 10, endpoint=False); rr = np.linspace(r0, r1, 10); V = []
        for q in rr:
            f = (q - r0) / (r1 - r0); tri = np.abs(((a * pl / (2 * np.pi)) % 1) * 2 - 1) * 2 - 1
            V.append(np.stack([q * np.cos(a + .05 * f), q * np.sin(a + .05 * f), z + amp * tri * (.2 + .8 * f) - .03 * f * f + 0 * a], 1))
        V = np.concatenate(V); s = len(a); q = []
        for i in range(9):
            k = i * s + np.arange(s); k2 = i * s + (np.arange(s) + 1) % s; q.append(np.stack([k, k2, k2 + s, k + s], 1))
        o = bl.make_mesh(name, V, np.concatenate(q), m['satin']); md = o.modifiers.new('s', 'SOLIDIFY'); md.thickness = .006; o.matrix_world = Mx; keep(o)
    for sx, an in ((-1, 200), (1, -22)):
        tl = np.array([(-.035, 0), (.035, 0), (.052, -.255), (.020, -.225), (-.012, -.262), (-.045, -.235)]) ; c, s = np.cos(np.radians(8 * sx)), np.sin(np.radians(8 * sx))
        tl = tl @ np.array([[c, s], [-s, c]]) + [sx * .038, -.06]
        o = bl.extrude_poly('tail', tl, .010, m['satin'], .002); o.matrix_world = Mx @ Matrix.Rotation(0, 4, 'X'); o.location = Mx @ o.location if False else o.location; keep(o)
        _ = an
    disc(.06, r, .0, .014, 26, 'ros1'); disc(.05, r * .82, .030, .011, 22, 'ros2')
    o = bl.lathe('rosc', [(.001, .052), (.160, .050), (.178, .040), (.182, .020), (.001, .015)][::-1], m['shirt'] if False else M.plain('rosc', srgb('#f3ead6'), .4, coat=.4), seg=64); o.matrix_world = Mx; keep(o)
    ik = M.plain('rosi', srgb('#a3231a'), .5)
    for tx, sz, yy in (('100%', .160, .044), ('HONEST', .100, -.070)):
        o = bl.text('rost', tx, 'fonts/BarlowCondensed-Bold.ttf', sz, ik, .006, .0, rot=(0, 0, 0)); o.data.offset = -.0016; o.data.space_character = 1.06; o.matrix_world = Mx @ Matrix.Translation((0, yy, .058)); keep(o)
