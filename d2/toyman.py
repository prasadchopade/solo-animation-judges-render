# Direction 2, the pilot's contestant: a designer toy. A huge wedge of a chest, tiny legs, a lantern jaw full of teeth.
# Clean vinyl shapes, every part its own colour. Units: feet at z = 0, facing -Y, about 3.35 tall.
import numpy as np, bpy, math
from mathutils import Matrix, Vector
from jl import bl, sdf as S, mats as M, garment as G, hand as H
from jl.sdf import srgb, v3, norm


def vinyl(name, color, rough=.30, coat=.35, sss=.12):
    """Soft moulded vinyl: an even colour, a wide soft highlight, the faintest orange peel."""
    m, t = M.new(name); co = M.coord(t); n = M.noise(t, co, 60, 2, .5); n2 = M.noise(t, co, 2.2, 2, .5)
    base = M.mixc(t, 1.0, color, M.ramp(t, n2, [(.3, (.96, .96, .96)), (.7, (1.03, 1.03, 1.03))]), 'MULTIPLY')
    M.out(t, M.principled(t, color=base, rough=M.maprange(t, n.outputs[0], .3, .7, rough - .03, rough + .05), spec=.45, coat=coat, coat_rough=.16, sss=sss, sss_r=(1, .55, .4), sss_s=.04, normal=M.bump(t, n, .03, .003))); return m


def materials():
    m = {}
    m['skin'] = vinyl('v_skin', srgb('#f7b3a0'), .34)
    m['suit'] = vinyl('v_suit', srgb('#1936c4'), .40, .14)
    m['suit_d'] = vinyl('v_suit_d', srgb('#0f2288'), .38, .14)
    m['navy'] = vinyl('v_navy', srgb('#59628c'), .34)
    m['white'] = vinyl('v_white', srgb('#f7f3ea'), .22, .6)
    m['eye'] = M.plain('v_eye', srgb('#fbfaf6'), .30, coat=.4, emit=.16) if False else M.emit_vinyl('v_eye', srgb('#fbfaf6'), .20)
    m['tie'] = vinyl('v_tie', srgb('#ffc928'), .26, .5)
    m['black'] = vinyl('v_black', srgb('#0b0a0f'), .16, .9, 0)
    m['shoe'] = vinyl('v_shoe', srgb('#f7f3ea'), .22, .7)
    m['red'] = vinyl('v_red', srgb('#e8402c'), .28, .5)
    m['gum'] = vinyl('v_gum', srgb('#5a1020'), .4)
    m['pupil'] = M.plain('v_pupil', (.004, .004, .007), .75, spec=.10)
    m['hair'] = vinyl('v_hair', srgb('#2e150b'), .24, .7, .02)
    m['tan'] = vinyl('v_tan', srgb('#9a4f22'), .24, .7); m['tan2'] = vinyl('v_tan2', srgb('#d79a5a'), .26, .6)
    return m


def extr(poly, y0=-1.6, y1=.0):
    poly = np.asarray(poly, float)

    def f(P):
        d = G.polydist(P[:, [0, 2]].astype(float), poly).astype(np.float32); e = np.abs(P[:, 1] - np.float32((y0 + y1) / 2)) - np.float32((y1 - y0) / 2)
        q = np.stack([d, e], 1); return np.minimum(q.max(1), 0) + np.sqrt((np.maximum(q, 0) ** 2).sum(1))
    return f


def pad(name, fn, poly, thick, mat, keep, k=.016, h=.008, y1=.0, under=None):
    """A clean raised piece: the body grown outward, cut to an outline, its edges rounded."""
    P = np.asarray(poly, float); f = S.inter(S.grow(fn, thick), extr(P, -1.6, y1), k=k)
    if under is not None: f = S.sub(f, S.grow(fn, under))
    return keep(bl.sculpt(name, f, (P[:, 0].min() - .05, -1.3, P[:, 1].min() - .05), (P[:, 0].max() + .05, y1 + .05, P[:, 1].max() + .05), h, mat))


class ToyHand(H.Style):
    mcp = {'index': (-0.36, 0.40, 0.02), 'middle': (-0.12, 0.46, 0.05), 'ring': (0.13, 0.43, 0.04), 'little': (0.36, 0.34, -0.01)}
    length = {'index': (.40, .27, .20), 'middle': (.44, .29, .21), 'ring': (.40, .28, .20), 'little': (.31, .21, .17)}
    radius = {'index': (.160, .152, .146, .132), 'middle': (.164, .156, .149, .135), 'ring': (.160, .152, .145, .131), 'little': (.146, .138, .130, .118)}
    thumb_root = (-.26, -.16, -.07); thumb_len = (.38, .30, .22); thumb_rad = (.195, .170, .160, .142)
    heel_y = -.30; wrist = (.25, .23, -.62, .82); plump = 1.10; nails = False; lines = False


CROSS = {'A': (dict(index=(4, -3, 3, 2, 4), middle=(-8, 18, 14, 6, -24)), -.42, .02), 'B': (dict(index=(15, -3, 3, 2, 2), middle=(-14, 18, 10, 6, -8)), -.43, .03), 'C': (dict(index=(8, -3, 3, 2, 2), middle=(-6, 18, 16, 6, -32)), -.42, .04)}


def hand_for(pose, cand=''):
    st = ToyHand()
    if pose != 'cross': return pose, st
    ps, xi, xm = CROSS[cand or 'A']
    st.mcp = dict(ToyHand.mcp, index=(xi, .40, .02), middle=(xm, .46, .05), ring=(.24, .40, .04), little=(.43, .32, -.01)); st.radius = dict(ToyHand.radius, index=(.134, .126, .118, .110), middle=(.136, .128, .120, .112)); st.length = dict(ToyHand.length, index=(.50, .34, .26), middle=(.54, .37, .28))
    return dict(H.P_CROSS, **ps), st


NEUT = dict(lid=.62, lid2=.62, low=.0, brow_r=.0, brow_l=.0, tilt_r=0., tilt_l=0., grin=1.0, open=0., wide=.0, skew=.0, gaze=(0., 0.))
TEXPR = dict(
    oath=dict(lid=.97, lid2=1.0, brow_r=.16, brow_l=.30, tilt_r=-.30, tilt_l=-.38, grin=.95, wide=-.10, gaze=(0., .12)),
    smug=dict(lid=.42, lid2=.50, brow_r=.0, brow_l=.35, grin=.8, skew=.25),
    beam=dict(lid=1.0, lid2=1.0, low=.55, brow_r=.4, brow_l=.4, grin=1.25, open=.45, wide=.12),
    outrage=dict(lid=1.0, lid2=1.0, brow_r=-.05, brow_l=-.05, tilt_r=1, tilt_l=1, grin=-.9, open=.8),
    innocent=dict(lid=1.0, lid2=1.0, brow_r=.8, brow_l=.8, tilt_r=-.8, tilt_l=-.8, grin=.35, wide=-.35, gaze=(0, .35)),
    sideeye=dict(lid=.50, lid2=.66, brow_r=-.15, brow_l=.5, grin=.5, skew=.35, gaze=(.55, 0)),
    caught=dict(lid=1.05, lid2=1.05, brow_r=.95, brow_l=.8, tilt_r=-1, tilt_l=-.9, grin=-.15, wide=.22, open=.12, gaze=(.35, 0)),
    laugh=dict(lid=1.0, lid2=1.0, low=1.0, brow_r=.5, brow_l=.5, grin=1.4, open=1.0, wide=.12),
    touched=dict(lid=.75, lid2=.75, brow_r=.6, brow_l=.6, tilt_r=-1, tilt_l=-1, grin=-.5, wide=-.3, gaze=(-.1, .25)),
    oh=dict(lid=1.05, lid2=1.05, brow_r=.95, brow_l=.95, grin=0., open=.9, wide=-.6),
)


def head(E, m, root, d=1.0):
    e = dict(NEUT); e.update(TEXPR[E] if isinstance(E, str) else E)

    def keep(o): o.parent = root; return o
    # local: chin at z = -.62, crown at +.62, front -Y. A pill with a lantern jaw.
    f = S.scale3(S.cone((0, .02, .20), (0, .0, -.10), .405, .415), (1.0, .92, 1.0))
    f = S.union(f, S.box((0, -.055, -.375 - .05 * e['open']), (.430, .375, .255 + .05 * e['open']), .20), k=.16)
    for s in (-1, 1):
        f = S.union(f, S.move(S.scale3(S.sphere((0, 0, 0), .125), (.45, 1, 1.15)), (s * .425, .05, .02)), k=.02)
        f = S.sub(f, S.ellip((s * .485, .035, .02), (.05, .07, .085)), k=.02)
    f = S.sub(f, S.tube([(0, -.50, -.52), (0, -.52, -.66)], .012), k=.04)                      # the cleft in the chin
    keep(bl.sculpt('t_head', f, (-.65, -.7, -.85), (.65, .6, .75), .012 * d, m['skin']))
    keep(bl.sculpt('t_nose', S.union(S.ellip((.0, -.455, -.005), (.070, .105, .085)), S.ellip((0, -.42, .06), (.048, .06, .10)), k=.05), (-.2, -.7, -.2), (.2, -.2, .25), .008 * d, m['skin']))
    drop = G.conform(f, [(-.05, .1), (.05, .1), (.05, .2), (-.05, .2)], start=-1.2, h=.05)[3]
    a = np.linspace(0, 2 * np.pi, 72, endpoint=False); h = .0075 * d
    for s, lid in ((-1, e['lid']), (1, e['lid2'])):
        c = np.array([s * .155, .165 + .008 * s]); rx, rz = .120, .152; tl = e['tilt_r'] if s < 0 else e['tilt_l']
        pad('t_eye', f, np.stack([c[0] + rx * np.cos(a), c[1] + rz * np.sin(a)], 1), .016, m['eye'], keep, .012, h)
        g = e['gaze']; pc = c + np.array([g[0] * .075 - s * .022, g[1] * .10 - .020])
        pad('t_pup', f, np.stack([pc[0] + .064 * np.cos(a), pc[1] + .080 * np.sin(a)], 1), .026, m['pupil'], keep, .010, h * .8)
        pad('t_hl', f, np.stack([pc[0] - .022 + .018 * np.cos(a), pc[1] + .036 + .021 * np.sin(a)], 1), .032, m['white'], keep, .006, h * .7)
        if lid < 1.0:
            zc = c[1] + rz * (2 * lid - 1); xs = np.linspace(-1, 1, 24) * rx * 1.10; edge = [(c[0] + x, zc + s * x * .55 * tl) for x in xs]
            up = [(c[0] + 1.12 * rx * np.cos(t), c[1] + 1.10 * rz * np.sin(t)) for t in np.linspace(0, np.pi, 30)]; up = [(x, max(z, zc + s * (x - c[0]) * .55 * tl)) for x, z in up]
            pad('t_lid', f, edge + up, .046, m['skin'], keep, .022, h)
        if e['low'] > .02:
            zc = c[1] - rz * (1 - 1.35 * e['low']); lo = [(c[0] + 1.12 * rx * np.cos(t), min(c[1] + 1.12 * rz * np.sin(t), zc)) for t in np.linspace(np.pi, 2 * np.pi, 30)]
            edge = [(c[0] + x, zc + .030 * (1 - (x / (rx * 1.1)) ** 2)) for x in np.linspace(1, -1, 24) * rx * 1.10]; pad('t_low', f, lo + edge, .046, m['skin'], keep, .022, h)
        b = e['brow_r'] if s < 0 else e['brow_l']; z = .338 + .095 * b
        pts = S.catmull([(s * .045, 0, z - .012 - .085 * tl), (s * .150, 0, z + .030), (s * .285, 0, z - .012 + .07 * tl)], 10); pp, nn = drop(pts[:, [0, 2]])
        keep(bl.sculpt('t_brow', S.tube(pp + nn * .012, np.interp(np.linspace(0, 1, len(pp)), [0, .4, 1], [.040, .045, .026])), pp.min(0) - .08, pp.max(0) + .08, .008 * d, m['black']))
    # the mouth: a slab of teeth
    gr, op, wd, sk = e['grin'], e['open'], e['wide'], e['skew']; w = .255 + .12 * wd + .03 * max(gr, 0); zc = -.255
    t = np.linspace(-1, 1, 34); topz = lambda x: zc + .060 * gr * (x / w) ** 2 + .030 * sk * x / w; hgt = .100 + .20 * op
    bz = lambda x: topz(x) - hgt * max(1 - (x / w) ** 2, 0) ** .6
    top = [(w * q, topz(w * q)) for q in t]; out = np.array(top + [(w * q, bz(w * q)) for q in t[::-1]]); cen = out.mean(0); dv = out - cen; big = cen + dv * 1.04 + dv / np.maximum(np.linalg.norm(dv, axis=1, keepdims=True), 1e-6) * .016
    pad('t_lips', f, big, .012, m['gum'], keep, .010, h)
    tw = w * .95; tt = [(tw * q, topz(tw * q) - .006) for q in t]; tb = [(tw * q, max(bz(tw * q) + .010, topz(tw * q) - .100)) for q in t[::-1]]; pad('t_teeth', f, np.array(tt + tb), .026, m['white'], keep, .012, h)
    for k in range(-3, 4):
        x = k * tw * .25; zt = topz(x) - .010; zb = max(bz(x) + .012, topz(x) - .096); p0, n0 = drop([(x, zt), (x, (zt + zb) / 2), (x, zb)]); keep(bl.tube_mesh('t_gap', list(p0 + n0 * .0255), .0030, m['gum'], seg=6))
    if op > .4:
        tg = np.array([(tw * .62 * q, bz(0) + .020 + .035 * (q * q)) for q in t] + [(tw * .62 * q, bz(0) + .085 - .03 * q * q) for q in t[::-1]]); pad('t_tongue', f, tg, .022, m['red'], keep, .014, h)
    # hair: a newsreader's helmet, parted at the side, not one strand out of place
    sk_ = S.scale3(S.cone((0, .02, .20), (0, .0, -.10), .405, .415), (1.0, .92, 1.0)); skh = S.grow(sk_, .062)
    cap = S.inter(skh, S.union(S.halfspace((-.10, -.42, -.90), -.470), S.box((0, .30, .16), (.6, .25, .34), .08)), k=.06)
    sw = S.tube(S.catmull([(.270, -.285, .500), (.12, -.330, .550), (-.10, -.330, .545), (-.30, -.260, .490), (-.405, -.130, .390)], 8), np.interp(np.linspace(0, 1, 33), [0, .35, .75, 1], [.030, .070, .075, .045])); cap = S.union(cap, sw, k=.09)
    cap = S.sub(cap, S.tube(S.catmull([(.275, -.40, .47), (.275, -.18, .625), (.245, .10, .665), (.18, .34, .570)], 8), .014), k=.030)
    keep(bl.sculpt('t_hair', cap, (-.7, -.65, -.4), (.7, .65, .85), .011 * d, m['hair'], disp=lambda P, N: -.007 * np.clip(np.sin((P[:, 0] * 1.0 - P[:, 1] * .5 + .1 * np.sin(P[:, 2] * 6)) * 46) - .35, 0, 1)))
    return e


def build(E='oath', root=None, detail=1.0, headrot=(-4, 0, 7), hs=.44, hs_l=.62, mirror_at=None):
    m = materials(); root = root or bl.empty('toyman'); info = {}; d = 1 / detail

    def keep(o): o.parent = root; return o
    # a roly-poly: all weight at the bottom, so he always rocks back up
    def pear(P):
        z = P[:, 2]; r = np.interp(z, [0.0, .10, .30, .60, .90, 1.25, 1.60, 1.90, 2.10, 2.26, 2.36], [.05, .42, .74, .93, .955, .86, .70, .575, .50, .40, .20]).astype(np.float32)
        q = np.sqrt(P[:, 0] ** 2 + (P[:, 1] / np.float32(.88)) ** 2); return (q - r) * np.float32(.62)
    tor = S.union(S.ellip((0, .0, .86), (.955, .85, .86)), S.ellip((0, .0, 1.62), (.66, .56, .62)), k=.42); tor = S.union(tor, S.ellip((0, .0, 2.02), (.56, .42, .26)), k=.20); _ = pear
    for s in (-1, 1): tor = S.union(tor, S.sphere((s * .50, .0, 1.98), .20), k=.14)
    seam = .62
    keep(bl.sculpt('t_torso', S.sub(S.inter(tor, S.halfspace((0, 0, -1), -seam)), S.union(S.tube([(0, -1.2, 1.34), (0, -1.0, seam)], .010), S.tube([(0, -1.2, seam + .03)] * 2, .001)), k=.02), (-1.2, -1.1, .5), (1.2, 1.1, 2.5), .016 * d, m['suit']))
    keep(bl.sculpt('t_base', S.inter(S.grow(tor, -.016), S.halfspace((0, 0, 1), seam)), (-1.2, -1.1, -.1), (1.2, 1.1, .8), .016 * d, m['navy']))
    sh = np.array([(.0, 2.32), (.16, 2.30), (.145, 2.05), (.0, 1.36), (-.145, 2.05), (-.16, 2.30)]); pad('t_shirt', tor, sh, .016, m['white'], keep, .012, .010 * d)
    tie = np.array([(0, 2.14), (.070, 2.12), (.052, 2.02), (.098, 1.60), (0, 1.40), (-.098, 1.60), (-.052, 2.02), (-.070, 2.12)]); pad('t_tie', tor, tie, .046, m['tie'], keep, .020, .008 * d)
    for s in (-1, 1):
        lap = np.array([(.0, 1.34), (.145, 2.04), (.170, 2.25), (.300, 2.20), (.350, 2.08), (.290, 2.04), (.430, 1.94), (.390, 1.68), (.140, 1.37)]) * [s, 1]; pad('t_lapel', tor, lap, .062, m['suit_d'], keep, .026, .009 * d)
        col = np.array([(.012, 2.19), (.04, 2.27), (.180, 2.31), (.165, 2.15), (.085, 2.08)]) * [s, 1]; pad('t_col', tor, col, .054, m['white'], keep, .020, .008 * d)
    for s in (-1, 1): pad('t_flap', tor, np.array([(s * .40, 1.085), (s * .70, 1.060), (s * .70, .955), (s * .41, .975)]), .034, m['suit_d'], keep, .020, .009 * d)
    drop = G.conform(tor, [(-.05, 1.2), (.05, 1.2), (.05, 1.3), (-.05, 1.3)], start=-1.6, h=.05)[3]
    for z in (1.18, .90):
        p, n = drop([(.0, z)]); o = bl.lathe('t_btn', [(.001, .030), (.046, .028), (.066, .012), (.064, -.01)][::-1], m['tie'], seg=40); o.rotation_euler = Matrix(S.frame(n[0]).tolist()).to_euler(); o.location = [float(x) for x in p[0]]; keep(o)
    # arms: soft thick tubes
    arms = {'l': [(.56, .0, 2.00), (.90, .12, 1.74), (1.04, .42, 1.32), (.80, .88, 1.00), (.39, 1.05, .96)], 'r': [(-.56, .0, 2.00), (-.92, .0, 1.86), (-1.14, -.10, 1.72), (-1.22, -.20, 2.00), (-1.22, -.26, 2.24)]}
    for k, s in (('l', 1), ('r', -1)):
        pts = arms[k]; L = G.Limb(pts, [.205, .200, .190, .172, .158], smooth=9, k=.03); e_ = np.array(pts[-1], np.float32); T = np.array(pts[-1]) - np.array(pts[-2]); T = (T / np.linalg.norm(T)).astype(np.float32)

        def ff(P, L=L, e_=e_, T=T): return S.smax(L.f(P), np.where(S.sphere(e_, .40)(P) < 0, (P - e_) @ T, np.float32(-1)).astype(np.float32), .03)
        keep(bl.sculpt('t_arm', ff, (-1.7, -.6, .9), (1.6, 1.4, 2.6), .015 * d, m['suit']))
        R_ = S.frame(T if k == 'r' else (T * .5 + np.array([0, 0, 1]) * .5)); cf = bl.lathe('t_cuff', [(.10, -.05), (.168, -.045), (.180, -.01), (.180, .07), (.168, .10), (.10, .105)], m['white'], seg=56); cf.rotation_euler = Matrix(R_.tolist()).to_euler(); cf.location = [float(x) for x in e_]; keep(cf)
        st_ = ToyHand()
        if k == 'l': st_.mcp = dict(ToyHand.mcp, index=(-.43, .40, .02), middle=(.03, .46, .05), ring=(.24, .40, .04), little=(.43, .32, -.01)); st_.radius = dict(ToyHand.radius, index=(.134, .126, .118, .108), middle=(.136, .128, .120, .110)); st_.length = dict(ToyHand.length, index=(.52, .36, .28), middle=(.54, .37, .28))
        hd = H.Hand(dict(H.P_CROSS, index=(23, 30, 4, 2, 1), middle=(-22, -10, 14, 6, -1)) if k == 'l' else 'oath', st_); wr = np.array(pts[-1]) + np.array(T) * .10; z = np.array([0, 0, 1.0])
        if k == 'l':
            face = (np.asarray(mirror_at, float) if mirror_at is not None else np.array([1.2, 1.6, 2.0])) - (wr + [0, .02, .26]); face /= np.linalg.norm(face); y_ = z - (z @ face) * face; y_ /= np.linalg.norm(y_); Y = y_ * np.cos(.20) + np.cross(y_, face) * np.sin(.20)
        else:
            face = np.array([.06, -1, -.05]); Y = np.array([.10, -.06, 1.0])
        Y /= np.linalg.norm(Y); fc = face - (face @ Y) * Y; fc /= np.linalg.norm(fc); X = np.cross(Y, -fc); Mx = Matrix(np.stack([X, Y, -fc], 1).tolist()).to_4x4()
        if k == 'l': Mx = Mx @ Matrix.Diagonal((-1, 1, 1, 1))
        Mx = Matrix.Translation([float(x) for x in wr]) @ Mx @ Matrix.Scale(hs_l if k == 'l' else hs, 4) @ Matrix.Translation((0, .62 if k == 'l' else .44, 0)); o = bl.sculpt('t_hand', hd.f, (-1.3, -1.0, -1.0), (.95, 1.65, .55), .016 * d, m['skin']); o.matrix_world = Mx; keep(o); info['hand_' + k] = Mx
    hr = bl.empty('t_headroot', (0, -.03, 2.82), headrot, 1.0); hr.parent = root; hr.scale = (1.03,) * 3; head(E, m, hr, d); info['head'] = hr
    keep(bl.sculpt('t_neck', S.cone((0, 0, 2.10), (0, .0, 2.40), .24, .24), (-.4, -.4, 1.9), (.4, .4, 2.6), .02, m['skin']))
    return root, info
