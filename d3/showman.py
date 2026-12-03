# Direction 3, the pilot's contestant, second design: a 1970s television showman carved from different woods.
# Ivory-wood suit with bell-bottoms, a red collar like two wings, a helmet of hair, a brass medallion, a television smile.
import numpy as np, bpy, math
from mathutils import Matrix, Vector
from jl import bl, sdf as S, mats as M, garment as G, hand as H
from jl.sdf import srgb, v3, norm
from .woodman import wood3d, wood_hand, limb_piece, ball, eye_mat, WStyle
from d1.frank_body import extr

CROSS = {'A': (dict(index=(4, -3, 3, 2, 4), middle=(-8, 16, 14, 6, -24)), -.39, .00), 'B': (dict(index=(15, -3, 3, 2, 2), middle=(-14, 16, 10, 6, -8)), -.40, .01), 'C': (dict(index=(8, -3, 3, 2, 2), middle=(-6, 16, 16, 6, -32)), -.39, .02)}


def hand_for(pose, cand=''):
    st = WStyle()
    if pose != 'cross': return pose, st
    ps, xi, xm = CROSS[cand or 'A']
    st.radius = dict(WStyle.radius, index=(.112, .105, .097, .088), middle=(.114, .107, .099, .090)); st.mcp = dict(WStyle.mcp, index=(xi, .46, 0), middle=(xm, .52, .02), ring=(.205, .48, .01), little=(.385, .40, -.02)); st.length = dict(WStyle.length, index=(.54, .38, .30), middle=(.60, .41, .31))
    return dict(H.P_CROSS, **ps), st


NEUT = dict(lid_r=.66, lid_l=.66, low_r=.10, low_l=.10, brow_r=.0, brow_l=.0, tilt_r=0., tilt_l=0., open=.0, wide=.0, smile=.4, skew=.0, gaze=(0., 0.))
SEXPR = dict(
    oath=dict(lid_r=.56, lid_l=.66, brow_r=.05, brow_l=.50, tilt_l=-.12, open=.34, wide=.80, smile=1.15, skew=.20, low_r=.25, low_l=.20),
    smug=dict(lid_r=.46, lid_l=.52, brow_r=.0, brow_l=.40, smile=.8, skew=.5),
    beam=dict(lid_r=.69, lid_l=.69, low_r=.95, low_l=.95, brow_r=.40, brow_l=.45, open=.45, wide=.75, smile=1.2),
    outrage=dict(lid_r=1.0, lid_l=1.0, low_r=0, low_l=0, brow_r=-.05, brow_l=-.02, tilt_r=1.0, tilt_l=1.0, open=.75, smile=-.7, wide=.1),
    innocent=dict(lid_r=.98, lid_l=.98, low_r=0, low_l=0, brow_r=.80, brow_l=.80, tilt_r=-.85, tilt_l=-.85, gaze=(0, .45), smile=.4, wide=-.35),
    sideeye=dict(lid_r=.48, lid_l=.64, brow_r=-.20, brow_l=.60, tilt_r=.30, gaze=(.62, 0), smile=.3, skew=.6),
    caught=dict(lid_r=1.06, lid_l=1.04, low_r=0, low_l=0, brow_r=.95, brow_l=.75, tilt_r=-1.0, tilt_l=-.85, gaze=(.5, -.05), open=.16, wide=.85, smile=-.30, skew=.4),
    laugh=dict(lid_r=.655, lid_l=.655, low_r=1.12, low_l=1.12, brow_r=.5, brow_l=.45, open=1.0, wide=.6, smile=1.1),
    touched=dict(lid_r=.58, lid_l=.58, low_r=.45, low_l=.45, brow_r=.45, brow_l=.45, tilt_r=-1.1, tilt_l=-1.1, gaze=(-.1, .25), smile=-.6, wide=-.2),
    oh=dict(lid_r=1.04, lid_l=1.04, low_r=0, low_l=0, brow_r=.95, brow_l=.9, open=.65, wide=-.95, smile=0),
)
ER = .165
EC = {'r': v3(-.188, -.380, .170), 'l': v3(.184, -.376, .186)}


def materials():
    m = {}
    m['skin'] = wood3d('pear', srgb('#b27f4c'), srgb('#e9bf8d'), (0.1, .05, 1), 12, figure=.04)
    m['skin_h'] = wood3d('pear_h', srgb('#b27f4c'), srgb('#e9bf8d'), (0, 1, .1), 18); m['maple_h'] = m['skin_h']
    m['ivory'] = wood3d('lacquer', srgb('#86b9dc'), srgb('#bfe0f4'), (.05, .1, 1), 13, rough=.30, coat=.45, fibre=.10)
    m['ivory2'] = wood3d('lacquer2', srgb('#74a8cd'), srgb('#a4cde7'), (.2, .1, 1), 16, rough=.46, coat=.10, fibre=.10)
    m['navy'] = wood3d('lacquer3', srgb('#12305f'), srgb('#2a5592'), (.2, .1, 1), 16, rough=.34, coat=.35, fibre=.12)
    m['linen'] = wood3d('lacquer4', srgb('#eeeae0'), srgb('#fdfbf6'), (.1, 0, 1), 15, rough=.40, coat=.15, fibre=.06)
    m['red'] = wood3d('padauk2', srgb('#7a130b'), srgb('#d63d22'), (.1, 0, 1), 17, rough=.28)
    m['hair'] = wood3d('mahogany', srgb('#2c0b09'), srgb('#7c2c1e'), (1, .2, .1), 22, rough=.32, coat=.40)
    m['walnut2'] = wood3d('walnut3', srgb('#2a140a'), srgb('#6d4022'), (.2, .1, 1), 17)
    m['cherry'] = wood3d('cherry2', srgb('#8a3d20'), srgb('#cf7f52'), (.1, .1, 1), 16)
    m['holly'] = wood3d('holly2', srgb('#e4dcc8'), srgb('#fbf6ea'), (0, .1, 1), 14, fibre=.14)
    m['wenge'] = wood3d('wenge3', srgb('#0d0806'), srgb('#2d1d14'), (.3, 0, 1), 26)
    m['brass'] = M.metal('s_brass', (.88, .64, .26), .14, .08)
    return m


def head(E, m, h=.013):
    e = dict(NEUT); e.update(SEXPR[E] if isinstance(E, str) else E); root = bl.empty('shead')

    def keep(o): o.parent = root; return o
    sm, oc, wd, sk = e['smile'], e['open'], e['wide'], e['skew'] * .05; ck = max(sm, 0)
    f = S.ellip((0, .03, .14), (.455, .480, .580)); f = S.union(f, S.ellip((.0, -.04, -.30), (.385, .400, .400)), k=.28)
    f = S.union(f, S.box((0, -.10, -.50 - .07 * oc), (.245, .270, .165), .13), k=.14); bare = f                        # a square chin
    f = S.sub(f, S.tube([(.005, -.42, -.50 - .07 * oc), (.005, -.43, -.64 - .07 * oc)], .010), k=.035)
    for s in (-1, 1): f = S.union(f, S.ellip((s * .270, -.320, -.090 + .05 * ck), (.130, .120, .115 + .02 * ck)), k=.11)
    for k, c in EC.items(): f = S.sub(f, S.ellip(c + v3(0, -.12, 0), (.178, .12, .168)), k=.07)
    # the nose: a clean wedge, like the fin of a sundial
    nz = S.inter(S.box((.004, -.48, .035), (.075, .20, .20), .03), S.halfspace(norm((0, -.80, .60)), .445), S.halfspace(norm((0, .25, -1)), .075), k=.035); nz = S.inter(nz, S.halfspace(norm((1, -.22, 0)), .165), S.halfspace(norm((-1, -.22, 0)), .165), k=.02); f = S.union(f, nz, k=.035)
    w = .155 + .085 * wd + .02 * ck; mz = -.315 - .01 * oc; lowz = mz - .012 - .190 * oc; hole = None
    cl, cr = v3(w + sk, -.345, mz + .060 * sm + .03 * e['skew']), v3(-w + sk, -.345, mz + .060 * sm - .03 * e['skew'])
    if oc > .05:                                                          # an open mouth: a smile-shaped cut, not a round hole
        t = np.linspace(-1, 1, 30); top = [(sk + w * q, mz + (.060 * sm) * q * q + .030 * e['skew'] * q + .012) for q in t]; bot = [(sk + w * q, mz + .060 * sm * q * q + .030 * e['skew'] * q - .010 - (.030 + .190 * oc) * max(1 - q * q, 0) ** .65) for q in t[::-1]]
        poly = np.array(top + bot); hole = S.inter(extr(poly, -1.0, -.15), S.halfspace((0, 1, 0), -.16), k=.01); f = S.sub(f, hole, k=.016)
    else:
        f = S.sub(f, S.tube(S.bez(cr, v3(sk, -.470, mz - .030 - .035 * sm), cl, n=14), [.005 + .010 * np.sin(np.pi * t) for t in np.linspace(0, 1, 14)]), k=.016)
    for s in (-1, 1): f = S.sub(f, S.tube([(s * (w + .055) + sk, -.395, mz + .10 * sm + .035), (s * (w + .080) + sk, -.370, mz + .05 * sm - .030)], .007), k=.030)
    skull = f
    for k, c in EC.items():
        o, lo = e['lid_' + k], e['low_' + k]; s = -1 if k == 'r' else 1; ang = np.radians(-58 * (1 - o) + 47 * o); tl = e['tilt_' + k]
        n = S.euler(0, -s * (tl * 14 + 4), 0) @ v3(0, np.sin(ang), np.cos(ang)); n /= np.linalg.norm(n); sh = S.shell(S.sphere(c, ER + .042), .040)
        ul = S.inter(sh, S.halfspace(-n, float(-(c @ n))), k=.022); al = np.radians(-46 + 50 * lo); q = S.euler(0, s * 5, 0) @ v3(0, -np.sin(al), -np.cos(al)); q /= np.linalg.norm(q)
        ll = S.inter(S.shell(S.sphere(c, ER + .036), .034), S.halfspace(-q, float(-(c @ q))), k=.018)
        lids = S.inter(S.union(ul, ll, k=.008), S.halfspace((0, 1, 0), float(c[1]) + .12)); skull = S.sub(S.union(skull, lids, k=.016), S.sphere(c, ER + .003))

    def knife(P, N):
        d1, d2 = S.worley(P * 4.6 + 3.1, 5); return -np.clip(d1, 0, .7) * .007 + S.fbm(P * 5, 2, 2) * .002
    keep(bl.sculpt('s_skull', skull, (-.7, -.85, -.95), (.7, .75, .85), h, m['skin'], disp=knife))
    if hole is not None:
        keep(bl.sculpt('s_in', S.inter(S.grow(hole, .010), S.halfspace((0, -1, 0), .290), k=.01), (-.45, -.60, -.85), (.45, .1, .1), .010, m['wenge']))
        tb = np.array([(x * .94 + sk * .06, z - .002) for x, z in top] + [(x * .94 + sk * .06, max(z, mz + .060 * sm * ((x - sk) / w) ** 2 - .070)) for x, z in bot]); keep(bl.sculpt('s_teeth', S.inter(extr(tb, -1.0, -.10), S.ellip((sk, -.165, mz), (.32, .240, .34)), k=.008), (-.4, -.6, -.6), (.4, -.15, .1), .006, m['holly']))
        if oc > .4: keep(bl.sculpt('s_tongue', S.ellip((sk, -.315, lowz + .020), (w * .52, .08, .036)), (-.4, -.6, -.9), (.4, .0, -.2), .009, m['red']))
    em = eye_mat()
    for k, c in EC.items():
        th = np.linspace(.001, np.pi - .001, 48); o = bl.lathe('s_eye', [(ER * np.sin(a), ER * np.cos(a)) for a in th[::-1]], em, seg=64); o.location = [float(x) for x in c]; g = e['gaze']; o.rotation_euler = (-g[1], 0, g[0] + (.05 if k == 'r' else -.05)); keep(o)
    for k, s in (('r', -1), ('l', 1)):
        bb, tl = e['brow_' + k], e['tilt_' + k]; z = .375 + .105 * bb
        p = S.catmull([(s * .055, -.455, z - .005 - .095 * tl), (s * .180, -.470, z + .036 - .01 * tl), (s * .300, -.410, z + .030 + .03 * tl), (s * .385, -.320, z - .030 + .08 * tl)], 8)
        fb = S.tube(p, np.interp(np.linspace(0, 1, len(p)), [0, .3, .7, 1], [.032, .046, .038, .014])); keep(bl.sculpt('s_brow', fb, np.min(p, 0) - .08, np.max(p, 0) + .08, .0075, m['walnut2']))
        # sideburns, cut square
        sb = S.inter(S.grow(skull, .030), S.move(S.box((0, 0, 0), (.085, .10, .20), .02), (s * .385, -.215, .020), S.euler(0, s * 6, s * 30)), k=.012); keep(bl.sculpt('s_burn', sb, (s * .40 - .25, -.5, -.3), (s * .40 + .25, .1, .3), .009, m['hair'], disp=lambda P, N: .004 * np.sin(P[:, 1] * 110)))
    # hair: a great carved helmet, brushed across from the side, covering the ears
    sk0 = S.ellip((0, .05, .16), (.575, .560, .600)); cap = S.inter(sk0, S.union(S.halfspace((0, -.55, -.835), -.205), S.box((0, .30, -.02), (.7, .42, .40), .14)), k=.06)
    cap = S.sub(cap, S.ellip((0, -.56, .06), (.398, .40, .520)), k=.05)
    fr = S.tube(S.catmull([(.35, -.250, .640), (.19, -.345, .750), (-.06, -.380, .770), (-.30, -.320, .690), (-.475, -.215, .480), (-.55, -.12, .20)], 8), np.interp(np.linspace(0, 1, 41), [0, .3, .7, 1], [.055, .105, .112, .080])); cap = S.union(cap, fr, k=.09)
    for s in (-1, 1): cap = S.union(cap, S.tube(S.catmull([(s * .49, -.10, .25), (s * .545, -.02, .06), (s * .540, .03, -.10), (s * .555, .02, -.18)], 6), [.13, .13, .12, .07][0:1][0] if False else np.interp(np.linspace(0, 1, 19), [0, .5, 1], [.12, .13, .06])), k=.10)
    cap = S.union(cap, S.inter(S.grow(bare, .060), S.halfspace((0, -1, 0), -.22), S.halfspace((0, 0, -1), .640), k=.05), k=.06)        # down the back of his head to the collar
    keep(bl.sculpt('s_hair', cap, (-.85, -.75, -.6), (.85, .80, .95), .0115, m['hair'], disp=lambda P, N: .0030 * np.sin((P[:, 0] * .9 + P[:, 2] * .75 + .10 * np.sin(P[:, 1] * 4)) * 60) + S.fbm(P * 3, 2, 3) * .006))
    return root, e


def build(E='oath', root=None, detail=1.0, headrot=(-4, 2, 7), hs=.40, mirror_at=None):
    m = materials(); outer = root or bl.empty('showman'); info = {}; d = 1 / detail; root = bl.empty('showman_in', (0, 0, .20)); root.parent = outer

    def keep(o): o.parent = root; return o
    tor = S.union(S.box((0, 0, 1.93), (.440, .215, .15), .13), S.ellip((0, -.04, 1.68), (.365, .255, .34)), k=.22); tor = S.union(tor, S.ellip((0, -.01, 1.26), (.260, .210, .28)), k=.16)
    tor = S.union(tor, S.move(S.scale3(S.cone((0, 0, .90), (0, 0, 1.24), .345, .250), (1, .80, 1)), (0, 0, 0)), k=.10); base = tor
    vop = np.array([(.185, 2.3), (.170, 2.04), (.016, 1.40), (-.016, 1.40), (-.170, 2.04), (-.185, 2.3)]); cut = np.array([(0, 1.20), (.012, 1.12), (.045, .99), (.085, .70), (-.085, .70), (-.045, .99), (-.012, 1.12)])
    j = S.inter(tor, S.box((0, 0, 1.58), (.8, .5, .66), .03), k=.02); j = S.sub(S.sub(j, extr(cut, -1, .0), k=.015), extr(vop, -1, -.02), k=.012)

    def chis(P, N):
        d1, d2 = S.worley(P * v3(3.4, 3.4, 2.0) + 1.7, 9); return -np.clip(d1, 0, .7) * .010 - .016 * np.exp(-(P[:, 0] / .010) ** 2) * (P[:, 1] > .05)
    keep(bl.sculpt('s_jacket', j, (-.8, -.45, .80), (.8, .45, 2.3), .011 * d, m['ivory'], disp=chis))
    keep(bl.sculpt('s_backcol', S.inter(S.grow(base, .034), extr(np.array([(-.215, 2.14), (.215, 2.14), (.245, 1.985), (0, 1.930), (-.245, 1.985)]), .02, 1.2), k=.014), (-.4, -.1, 1.85), (.4, .5, 2.25), .009 * d, m['navy']))
    for s in (-1, 1): keep(bl.sculpt('s_vent', S.inter(S.grow(base, .016), extr(np.array([(s * .006, 1.22), (s * .15, 1.22), (s * .17, .93), (s * .012, .93)]), .02, 1.2), k=.012), (-.4, -.1, .85), (.4, .5, 1.35), .009 * d, m['ivory2']))
    keep(bl.sculpt('s_shirt', S.inter(S.grow(base, -.020), S.box((0, -.1, 1.65), (.22, .4, .55), .02)), (-.3, -.5, 1.05), (.3, .2, 2.25), .009 * d, m['linen']))
    keep(bl.sculpt('s_hips', S.inter(S.grow(base, -.012), S.box((0, 0, 1.00), (.5, .5, .22), .05)), (-.5, -.4, .7), (.5, .4, 1.3), .013 * d, m['ivory2']))

    def pad(nm, poly, thick, mat, h=.008, k=.012, fn=base):
        P = np.asarray(poly, float); keep(bl.sculpt(nm, S.inter(S.grow(fn, thick), extr(P, -1.2, -.02), k=k), (P[:, 0].min() - .05, -.8, P[:, 1].min() - .05), (P[:, 0].max() + .05, .05, P[:, 1].max() + .05), h * d, mat))
    for s in (-1, 1):
        pad('s_lapel', np.array([(.018, 1.31), (.085, 1.46), (.160, 1.76), (.185, 2.00), (.300, 2.00), (.275, 1.93), (.395, 1.885), (.360, 1.66), (.220, 1.45), (.070, 1.30)]) * [s, 1], .022, m['navy'])
        pad('s_trim', np.array([(.250, 1.470), (.372, 1.660), (.410, 1.888), (.384, 1.895), (.346, 1.668), (.232, 1.486)]) * [s, 1], .030, m['walnut2'], .007, .006)
        pad('s_pocket', np.array([(.140, 1.130), (.300, 1.120), (.305, 1.050), (.142, 1.062)]) * [s, 1], .016, m['navy'])
        pad('s_collar', np.array([(.010, 2.02), (.060, 2.14), (.190, 2.16), (.425, 1.860), (.300, 1.895), (.165, 1.890), (.075, 1.930)]) * [s, 1], .048, m['linen'], .008, .016)
    drop = G.conform(base, [(-.05, 1.2), (.05, 1.2), (.05, 1.3), (-.05, 1.3)], start=-1.0, h=.05)[3]
    p, n = drop([(.0, 1.255)]); o = bl.lathe('s_btn', [(.001, .026), (.030, .024), (.044, .010), (.042, 0)][::-1], m['brass'], seg=40); o.rotation_euler = Matrix(S.frame(n[0]).tolist()).to_euler(); o.location = [float(x) for x in p[0]]; keep(o)
    bow = S.union(S.ellip((0, 0, 0), (.046, .050, .056)), *[S.union(S.move(S.ellip((0, 0, 0), (.115, .048, .085)), (s * .135, .006, 0), S.euler(0, s * 8, 0)), S.move(S.box((0, 0, 0), (.020, .040, .098), .018), (s * .225, .012, 0), S.euler(0, s * 8, 0)), k=.05) for s in (-1, 1)], k=.012)
    for zz_ in (1.46, 1.62, 1.78):
        p, n = drop([(.0, zz_)]); o = bl.lathe('s_stud', [(.001, .014), (.016, .011), (.022, 0)][::-1], m['navy'], seg=24); o.rotation_euler = Matrix(S.frame(n[0]).tolist()).to_euler(); o.location = [float(x) for x in p[0] - n[0] * .022]; keep(o)
    p, n = drop([(.0, 2.005)]); o = bl.sculpt('s_bow', bow, (-.3, -.12, -.16), (.3, .12, .16), .0075 * d, m['red']); o.location = [float(x) for x in p[0] + n[0] * .095 + np.array([0, 0, .060])]; o.rotation_euler = (0, math.radians(-4), 0); keep(o)
    keep(bl.lathe('s_neck', [(.001, 2.50), (.105, 2.50), (.135, 2.46), (.122, 2.42), (.130, 2.36), (.108, 2.32), (.104, 2.22), (.125, 2.16), (.15, 2.06), (.001, 2.04)][::-1], m['skin'], seg=64))
    arms = {'l': [(.520, .0, 1.985), (.735, .18, 1.30), (.110, .63, .80)], 'r': [(-.520, .0, 1.985), (-.915, -.08, 1.62), (-.975, -.26, 2.20)]}
    for k, s in (('l', 1), ('r', -1)):
        a, b, c = [np.array(q, float) for q in arms[k]]
        ball(a, .132, m['ivory2'], root); limb_piece(a, b, .140, .112, m['ivory'], root, h=.011 * d, name='uarm'); ball(b, .112, m['ivory2'], root); limb_piece(b, c, .112, .118, m['ivory'], root, h=.011 * d, waist=-.02, name='farm')
        dd = (c - b) / np.linalg.norm(c - b); cf = bl.lathe('s_cuff', [(.085, -.03), (.130, -.025), (.142, .03), (.150, .085), (.118, .09)], m['linen'], seg=56); cf.rotation_euler = Matrix(S.frame(dd).tolist()).to_euler(); cf.location = [float(x) for x in c - dd * .075]; keep(cf)
        if k == 'l':
            fc = (np.asarray(mirror_at, float) if mirror_at is not None else np.array([1.2, 1.6, 1.9])) - np.array([0, 0, .20]) - (c + np.array([0, .02, .20])); fc[2] = .05 * np.linalg.norm(fc[:2]); fc /= np.linalg.norm(fc); z_ = np.array([0, 0, 1.0]); y_ = z_ - (z_ @ fc) * fc; y_ /= np.linalg.norm(y_); Y = y_ * np.cos(.16) + np.cross(y_, fc) * np.sin(.16); pose = 'cross'
        else:
            Y, fc, pose = np.array([.10, -.05, 1.0]), np.array([.06, -1, -.05]), 'oath'
        st_ = WStyle(); st_.radius = dict(WStyle.radius, index=(.112, .105, .097, .086), middle=(.114, .107, .099, .088)); st_.mcp = dict(WStyle.mcp, index=(-.395, .46, 0), middle=(.015, .52, .02), ring=(.205, .48, .01), little=(.385, .40, -.02)); st_.length = dict(WStyle.length, index=(.54, .38, .30), middle=(.58, .40, .30))
        hr, hdj = wood_hand(pose, m, hs) if k == 'r' else wood_hand(dict(H.P_CROSS, index=(18.5, 18, 4, 2, 0), middle=(-17.5, -7, 13, 6, 0)), m, hs, style=st_); Y = Y / np.linalg.norm(Y); fc = fc - (fc @ Y) * Y; fc /= np.linalg.norm(fc); X = np.cross(Y, -fc); Mx = Matrix(np.stack([X, Y, -fc], 1).tolist()).to_4x4()
        if k == 'l': Mx = Mx @ Matrix.Diagonal((-1, 1, 1, 1))
        Mx = Matrix.Translation([float(x) for x in c]) @ Mx @ Matrix.Scale(hs * (1.56 if k == 'l' else 1.0), 4) @ Matrix.Translation((0, .40, 0)); hr.scale = (1, 1, 1); hr.matrix_world = Mx; keep(hr); info['hand_' + k] = Matrix.Translation((0, 0, .20)) @ Mx
    # bell-bottoms, and platform shoes just showing
    for s in (-1, 1):
        fw = -.07 if s > 0 else .05
        f = S.union(S.cone((s * .150, 0, .95), (s * .178, fw * .6, .40), .160, .104), S.cone((s * .178, fw * .6, .42), (s * .205, fw, -.075), .104, .225), k=.06); f = S.inter(f, S.halfspace((0, 0, -1), .085), k=.012)
        f = S.sub(f, S.cone((s * .205, fw, -.10), (s * .20, fw, .12), .200, .09), k=.02)
        keep(bl.sculpt('s_bell', f, (-.6, -.45, -.15), (.6, .45, 1.15), .012 * d, m['ivory'], disp=lambda P, N, s=s, fw=fw: .012 * np.exp(-((P[:, 0] - s * .19) / .030) ** 2) * (P[:, 1] < fw)))
        o = bl.tube_mesh('s_hem', [(s * .205 + .218 * np.cos(a), fw + .218 * np.sin(a), -.070) for a in np.linspace(0, 2 * np.pi, 72, endpoint=False)], .010, m['walnut2'], seg=8, closed=True); keep(o)
        sh = S.union(S.ellip((0, -.20, -.10), (.100, .150, .070)), S.ellip((0, .02, -.09), (.095, .14, .08)), k=.06); so = S.inter(S.grow(sh, .016), S.box((0, -.10, -.185), (.2, .4, .045), .012)); R_ = S.euler(0, 0, s * 20)
        keep(bl.sculpt('s_shoe', S.move(S.inter(sh, S.halfspace((0, 0, -1), .150), k=.01), (s * .205, fw - .04, 0), R_), (-.7, -.65, -.3), (.7, .4, .1), .010 * d, m['red'])); keep(bl.sculpt('s_sole', S.move(S.union(S.box((0, -.20, -.175), (.092, .125, .030), .02), S.box((0, .05, -.165), (.080, .080, .040), .02), k=.03), (s * .205, fw - .04, 0), R_), (-.7, -.65, -.3), (.7, .4, .0), .010 * d, m['walnut2']))
    hr, e = head(E, m, .0125 * d); hr.location = (0, -.01, 2.90); hr.scale = (.84,) * 3; hr.rotation_euler = [math.radians(a) for a in headrot]; keep(hr); info['head'] = hr
    return outer, info
