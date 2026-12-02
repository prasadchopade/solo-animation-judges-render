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
    m['skin'] = vinyl('v_skin', srgb('#f08f6f'), .34)
    m['suit'] = vinyl('v_suit', srgb('#1d3fe0'), .28)
    m['suit_d'] = vinyl('v_suit_d', srgb('#1229a0'), .26)
    m['navy'] = vinyl('v_navy', srgb('#0b1547'), .28)
    m['white'] = vinyl('v_white', srgb('#f7f3ea'), .22, .6)
    m['tie'] = vinyl('v_tie', srgb('#ffc928'), .26, .5)
    m['black'] = vinyl('v_black', srgb('#0b0a0f'), .16, .9, 0)
    m['shoe'] = vinyl('v_shoe', srgb('#f7f3ea'), .22, .7)
    m['red'] = vinyl('v_red', srgb('#e8402c'), .28, .5)
    m['gum'] = vinyl('v_gum', srgb('#5a1020'), .4)
    return m


class ToyHand(H.Style):
    mcp = {'index': (-0.36, 0.40, 0.02), 'middle': (-0.12, 0.46, 0.05), 'ring': (0.13, 0.43, 0.04), 'little': (0.36, 0.34, -0.01)}
    length = {'index': (.40, .27, .20), 'middle': (.44, .29, .21), 'ring': (.40, .28, .20), 'little': (.31, .21, .17)}
    radius = {'index': (.160, .152, .146, .132), 'middle': (.164, .156, .149, .135), 'ring': (.160, .152, .145, .131), 'little': (.146, .138, .130, .118)}
    thumb_root = (-.26, -.16, -.07); thumb_len = (.38, .30, .22); thumb_rad = (.195, .170, .160, .142)
    heel_y = -.30; wrist = (.27, .25, -1.1, .80); plump = 1.10; nails = False; lines = False


NEUT = dict(lid=.62, lid2=.62, low=.0, brow_r=.0, brow_l=.0, tilt_r=0., tilt_l=0., grin=1.0, open=0., wide=.0, skew=.0, gaze=(0., 0.))
TEXPR = dict(
    oath=dict(lid=.58, lid2=.70, brow_r=.05, brow_l=.42, grin=1.0, skew=.12),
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
    # eyes: two ovals let into the face, black pupils, vinyl lids
    for s, lid in ((-1, e['lid']), (1, e['lid2'])):
        c = np.array([s * .155, .185 + .008 * s]); rx, rz = .118, .150
        a = np.linspace(0, 2 * np.pi, 60, endpoint=False); ov = np.stack([c[0] + rx * np.cos(a), c[1] + rz * np.sin(a)], 1)
        V, Q, xz, _ = G.conform(f, ov, start=-1.2, offset=.002, thick=.020, h=.008 * d); keep(bl.make_mesh('t_eye', V, Q, m['white'], uv=xz))
        g = e['gaze']; pc = c + np.array([g[0] * .075 - s * .022, g[1] * .10 - .012]); pv = np.stack([pc[0] + .062 * np.cos(a), pc[1] + .078 * np.sin(a)], 1)
        V, Q, xz, _ = G.conform(f, pv, start=-1.2, offset=.016, thick=.014, h=.006 * d); keep(bl.make_mesh('t_pup', V, Q, m['black'], uv=xz))
        hl = np.stack([pc[0] - .022 + .020 * np.cos(a), pc[1] + .034 + .024 * np.sin(a)], 1); V, Q, xz, _ = G.conform(f, hl, start=-1.2, offset=.030, thick=.006, h=.005 * d); keep(bl.make_mesh('t_hl', V, Q, m['white'], uv=xz))
        tl = e['tilt_r'] if s < 0 else e['tilt_l']
        if lid < 1.0:
            zc = c[1] + rz * (2 * lid - 1); n = 24; xs = np.linspace(-1, 1, n) * rx * 1.10; edge = [(c[0] + x, zc - s * tl * .12 * x * 0 + s * x * .10 * tl) for x in xs]
            up = [(c[0] + 1.12 * rx * np.cos(t), c[1] + 1.10 * rz * np.sin(t)) for t in np.linspace(0, np.pi, 30)]; up = [(x, max(z, zc)) for x, z in up]
            V, Q, xz, _ = G.conform(f, np.array(edge[::-1][::-1] + up), start=-1.2, offset=.018, thick=.034, h=.007 * d); keep(bl.make_mesh('t_lid', V, Q, m['skin'], uv=xz))
        if e['low'] > .02:
            zc = c[1] - rz * (1 - 1.35 * e['low']); lo = [(c[0] + 1.12 * rx * np.cos(t), c[1] + 1.12 * rz * np.sin(t)) for t in np.linspace(np.pi, 2 * np.pi, 30)]; lo = [(x, min(z, zc)) for x, z in lo]
            edge = [(c[0] + x, zc + .030 * (1 - (x / (rx * 1.1)) ** 2)) for x in np.linspace(1, -1, 24) * rx * 1.10]
            V, Q, xz, _ = G.conform(f, np.array(lo + edge), start=-1.2, offset=.018, thick=.034, h=.007 * d); keep(bl.make_mesh('t_low', V, Q, m['skin'], uv=xz))
        b = e['brow_r'] if s < 0 else e['brow_l']; z = .385 + .105 * b
        pts = S.catmull([(s * .045, 0, z - .012 - .085 * tl), (s * .150, 0, z + .030), (s * .285, 0, z - .012 + .07 * tl)], 10); pp, nn = drop(pts[:, [0, 2]])
        keep(bl.sculpt('t_brow', S.tube(pp + nn * .012, np.interp(np.linspace(0, 1, len(pp)), [0, .4, 1], [.042, .046, .026])), pp.min(0) - .08, pp.max(0) + .08, .008 * d, m['black']))
    # the mouth: a slab of teeth
    gr, op, wd, sk = e['grin'], e['open'], e['wide'], e['skew']; w = .245 + .12 * wd + .03 * max(gr, 0); zc = -.265
    t = np.linspace(-1, 1, 30); top = [(w * x, zc + .060 * gr * x * x + .030 * sk * x) for x in t]; hgt = .085 + .20 * op
    bot = [(w * x, zc + .060 * gr * x * x + .030 * sk * x - hgt * max(1 - x * x, 0) ** .6) for x in t[::-1]]
    out = np.array(top + bot); cen = out.mean(0); big = cen + (out - cen) * 1.10 + (out - cen) / np.maximum(np.linalg.norm(out - cen, axis=1, keepdims=True), 1e-6) * .012
    V, Q, xz, _ = G.conform(f, big, start=-1.2, offset=.000, thick=.014, h=.008 * d); keep(bl.make_mesh('t_lips', V, Q, m['gum'], uv=xz))
    tb = [(x, max(z, zc + .060 * gr * (x / w) ** 2 - .085)) for x, z in bot] if op > .15 else bot
    V, Q, xz, _ = G.conform(f, np.array(top + tb), start=-1.2, offset=.012, thick=.016, h=.007 * d); keep(bl.make_mesh('t_teeth', V, Q, m['white'], uv=xz))
    for k in range(-3, 4):
        x = k * w * .25; p0, n0 = drop([(x, zc + .060 * gr * (x / w) ** 2 + .030 * sk * x / w - .004), (x, zc + .060 * gr * (x / w) ** 2 + .030 * sk * x / w - .078 * max(1 - (x / w) ** 2, .05) ** .6)])
        o = bl.tube_mesh('t_gap', list(p0 + n0 * .0275), .0032, m['gum'], seg=6); keep(o)
    if op > .4:
        tg = np.array([(x * .62, z * 1.0) for x, z in [(w * q, zc - hgt * .62 - .05 * (1 - q * q)) for q in t] + [(w * q, zc - hgt * .62 + .04 * (1 - q * q)) for q in t[::-1]]]); V, Q, xz, _ = G.conform(f, tg, start=-1.2, offset=.010, thick=.014, h=.008 * d); keep(bl.make_mesh('t_tongue', V, Q, m['red'], uv=xz))
    # hair: one glossy wave and a skull cap
    cap = S.inter(S.grow(S.scale3(S.cone((0, .02, .20), (0, .0, -.10), .405, .415), (1.0, .92, 1.0)), .030), S.union(S.halfspace((0, -.35, -.94), -.335), S.box((0, .30, .20), (.6, .22, .26), .08)), k=.05)
    wv = S.tube(S.catmull([(.36, -.02, .44), (.20, -.30, .57), (-.10, -.40, .66), (-.36, -.30, .70), (-.50, -.16, .62), (-.47, -.12, .52)], 8), np.interp(np.linspace(0, 1, 41), [0, .2, .5, .75, 1], [.11, .17, .19, .13, .03]))
    keep(bl.sculpt('t_hair', S.union(cap, wv, k=.10), (-.8, -.75, -.3), (.8, .65, 1.1), .013 * d, m['black'], disp=lambda P, N: -.012 * np.clip(np.sin((P[:, 1] * .7 + P[:, 2]) * 34) - .55, 0, 1) * (P[:, 2] > .36)))
    return e


def build(E='oath', root=None, detail=1.0, headrot=(-4, 0, 7), hs=.50, mirror_at=None):
    m = materials(); root = root or bl.empty('toyman'); info = {}; d = 1 / detail

    def keep(o): o.parent = root; return o
    # the wedge
    tor = S.scale3(S.cone((0, 0, 1.78), (0, 0, .98), .600, .255), (1.20, .70, 1.0)); tor = S.union(tor, S.ellip((0, .0, 2.02), (.70, .36, .26)), k=.22)
    for s in (-1, 1): tor = S.union(tor, S.sphere((s * .66, .0, 1.98), .215), k=.12)
    tor = S.inter(tor, S.halfspace((0, 0, -1), -.86), k=.05)
    keep(bl.sculpt('t_torso', S.sub(tor, S.tube([(0, -.6, 1.30), (0, -.5, .80)], .010), k=.02), (-1.1, -.8, .7), (1.1, .8, 2.5), .016 * d, m['suit']))
    sh = np.array([(.0, 2.32), (.16, 2.30), (.145, 2.05), (.0, 1.36), (-.145, 2.05), (-.16, 2.30)]); V, Q, xz, _ = G.conform(tor, sh, start=-1.4, offset=.002, thick=.018, h=.010 * d); keep(bl.make_mesh('t_shirt', V, Q, m['white'], uv=xz))
    tie = np.array([(0, 2.14), (.070, 2.12), (.052, 2.02), (.090, 1.62), (0, 1.43), (-.090, 1.62), (-.052, 2.02), (-.070, 2.12)]); V, Q, xz, _ = G.conform(tor, tie, start=-1.4, offset=.018, thick=.030, h=.009 * d); keep(bl.make_mesh('t_tie', V, Q, m['tie'], uv=xz))
    for s in (-1, 1):
        lap = np.array([(.0, 1.34), (.145, 2.04), (.175, 2.27), (.330, 2.22), (.400, 2.09), (.335, 2.05), (.480, 1.97), (.380, 1.70), (.130, 1.38)]) * [s, 1]; V, Q, xz, drop = G.conform(tor, lap, start=-1.4, offset=.004, thick=.050, h=.010 * d, swell=.02); keep(bl.make_mesh('t_lapel', V, Q, m['suit_d'], uv=xz))
        col = np.array([(.012, 2.19), (.04, 2.27), (.180, 2.31), (.165, 2.15), (.085, 2.08)]) * [s, 1]; V, Q, xz, _ = G.conform(tor, col, start=-1.4, offset=.020, thick=.034, h=.008 * d); keep(bl.make_mesh('t_col', V, Q, m['white'], uv=xz))
    for q in ([(.42, 1.78), (.44, 1.93), (.50, 1.82), (.55, 1.95), (.60, 1.79)],):
        V, Q, xz, _ = G.conform(tor, np.array(q), start=-1.4, offset=.012, thick=.024, h=.008 * d); keep(bl.make_mesh('t_sq', V, Q, m['tie'], uv=xz))
    for z in (1.24, 1.06):
        p, n = drop([(.0, z)]); o = bl.lathe('t_btn', [(.001, .030), (.038, .028), (.056, .012), (.054, -.01)][::-1], m['tie'], seg=40); o.rotation_euler = Matrix(S.frame(n[0]).tolist()).to_euler(); o.location = [float(x) for x in p[0]]; keep(o)
    keep(bl.sculpt('t_hips', S.union(S.ellip((0, 0, .86), (.315, .235, .19)), k=0), (-.5, -.4, .6), (.5, .4, 1.1), .016 * d, m['navy']))
    for s in (-1, 1):
        fw = -.07 if s > 0 else .05
        keep(bl.sculpt('t_leg', S.union(S.cone((s * .165, 0, .86), (s * .185, fw, .26), .195, .135), k=0), (-.5, -.4, .05), (.5, .4, 1.1), .015 * d, m['navy']))
        o = bl.tube_mesh('t_hem', [(s * .185 + .140 * np.cos(a), fw + .140 * np.sin(a), .215) for a in np.linspace(0, 2 * np.pi, 48, endpoint=False)], .030, m['navy'], seg=14, closed=True); keep(o)
        f0 = S.union(S.ellip((0, -.17, .10), (.145, .225, .105)), S.ellip((0, .03, .11), (.135, .14, .115)), k=.08); f0 = S.inter(f0, S.halfspace((0, 0, -1), -.035), k=.015)
        keep(bl.sculpt('t_shoe', S.move(f0, (s * .185, fw, 0), S.euler(0, 0, s * 24)), (-.7, -.65, -.02), (.7, .4, .35), .011 * d, m['shoe'])); sole = S.inter(S.grow(f0, .018), S.box((0, -.08, .022), (.3, .4, .022), .012)); keep(bl.sculpt('t_sole', S.move(sole, (s * .185, fw, 0), S.euler(0, 0, s * 24)), (-.7, -.65, -.02), (.7, .4, .2), .011 * d, m['red']))
    # arms: soft thick tubes
    arms = {'l': [(.66, .0, 1.98), (.98, .10, 1.66), (1.06, .22, 1.34), (.70, .60, 1.26), (.28, .76, 1.34)], 'r': [(-.66, .0, 1.98), (-1.00, .0, 1.74), (-1.20, -.10, 1.60), (-1.28, -.20, 1.90), (-1.28, -.26, 2.16)]}
    for k, s in (('l', 1), ('r', -1)):
        pts = arms[k]; L = G.Limb(pts, [.205, .200, .190, .172, .158], smooth=9, k=.03); e_ = np.array(pts[-1], np.float32); T = np.array(pts[-1]) - np.array(pts[-2]); T = (T / np.linalg.norm(T)).astype(np.float32)

        def ff(P, L=L, e_=e_, T=T): return S.smax(L.f(P), np.where(S.sphere(e_, .40)(P) < 0, (P - e_) @ T, np.float32(-1)).astype(np.float32), .03)
        keep(bl.sculpt('t_arm', ff, (-1.7, -.6, .9), (1.6, 1.2, 2.5), .015 * d, m['suit']))
        R_ = S.frame(T); cf = bl.lathe('t_cuff', [(.10, -.05), (.168, -.045), (.180, -.01), (.180, .07), (.168, .10), (.10, .105)], m['white'], seg=56); cf.rotation_euler = Matrix(R_.tolist()).to_euler(); cf.location = [float(x) for x in e_]; keep(cf)
        hd = H.Hand('cross' if k == 'l' else 'oath', ToyHand()); wr = np.array(pts[-1]) + np.array(T) * .10; z = np.array([0, 0, 1.0])
        if k == 'l':
            face = (np.asarray(mirror_at, float) if mirror_at is not None else np.array([1.2, 1.6, 2.0])) - (wr + [0, .02, .26]); face /= np.linalg.norm(face); y_ = z - (z @ face) * face; y_ /= np.linalg.norm(y_); Y = y_ * np.cos(.12) - np.cross(y_, face) * np.sin(.12)
        else:
            face = np.array([.06, -1, -.05]); Y = np.array([.10, -.06, 1.0])
        Y /= np.linalg.norm(Y); fc = face - (face @ Y) * Y; fc /= np.linalg.norm(fc); X = np.cross(Y, -fc); Mx = Matrix(np.stack([X, Y, -fc], 1).tolist()).to_4x4()
        if k == 'l': Mx = Mx @ Matrix.Diagonal((-1, 1, 1, 1))
        Mx = Matrix.Translation([float(x) for x in wr]) @ Mx @ Matrix.Scale(hs, 4) @ Matrix.Translation((0, .44, 0)); o = bl.sculpt('t_hand', hd.f, (-1.3, -1.0, -1.0), (.95, 1.65, .55), .016 * d, m['skin']); o.matrix_world = Mx; keep(o); info['hand_' + k] = Mx
    hr = bl.empty('t_headroot', (0, -.03, 2.82), headrot, 1.0); hr.parent = root; hr.scale = (.94,) * 3; head(E, m, hr, d); info['head'] = hr
    keep(bl.sculpt('t_neck', S.cone((0, 0, 2.10), (0, .0, 2.40), .24, .24), (-.4, -.4, 1.9), (.4, .4, 2.6), .02, m['skin']))
    return root, info
