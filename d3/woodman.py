# Direction 3, the pilot's contestant: carved from different woods, jointed like an artist's figure.
# A beanpole: long neck, long legs, a turned peg of a nose that doesn't grow. Units: feet at z = 0, facing -Y, about 3.5 tall.
import numpy as np, bpy, math
from mathutils import Matrix, Vector
from jl import bl, sdf as S, mats as M, garment as G, hand as H
from jl.sdf import srgb, v3, norm


# ------------------------------------------------------------------------------------------------ wood as a solid
def wood3d(name, dark, light, axis=(0, 0, 1), ring=16.0, off=(.35, .22, 0), rough=.34, coat=.35, warp=.10, fibre=.35, figure=.0):
    """A block of wood: growth rings round a trunk axis, fibres along it. Any cut through it shows the right grain."""
    m, t = M.new(name); co = M.coord(t)
    R = S.frame(axis)                                                     # trunk axis -> local z
    rows = [M.nd(t, 'ShaderNodeVectorMath', {0: co, 1: tuple(float(x) for x in R[:, k])}, operation='DOT_PRODUCT').outputs['Value'] for k in range(3)]
    rnd = M.nd(t, 'ShaderNodeObjectInfo').outputs['Random']
    ox = M.mth(t, 'ADD', off[0], M.mth(t, 'MULTIPLY', M.mth(t, 'SUBTRACT', rnd, .5), .25))
    x = M.mth(t, 'ADD', rows[0], ox); y = M.mth(t, 'ADD', rows[1], off[1])
    loc = M.nd(t, 'ShaderNodeCombineXYZ', {0: x, 1: y, 2: M.mth(t, 'MULTIPLY', rows[2], .16)})
    n1 = M.noise(t, loc, 2.2, 3, .5); n2 = M.noise(t, loc, 7.0, 3, .55)
    r = M.mth(t, 'SQRT', M.mth(t, 'ADD', M.mth(t, 'MULTIPLY', x, x), M.mth(t, 'MULTIPLY', y, y)))
    r = M.mth(t, 'ADD', r, M.mth(t, 'ADD', M.mth(t, 'MULTIPLY', M.mth(t, 'SUBTRACT', n1.outputs[0], .5), warp), M.mth(t, 'MULTIPLY', M.mth(t, 'SUBTRACT', n2.outputs[0], .5), warp * .22)))
    ph = M.mth(t, 'FRACT', M.mth(t, 'MULTIPLY', r, ring))
    late = M.mth(t, 'POWER', ph, 2.6)                                     # pale early wood, a dark late edge
    sharp = M.maprange(t, ph, .985, 1.0, 1.0, 0.0); ringv = M.mth(t, 'MULTIPLY', late, sharp)
    fv = M.nd(t, 'ShaderNodeCombineXYZ', {0: M.mth(t, 'MULTIPLY', rows[0], 55), 1: M.mth(t, 'MULTIPLY', rows[1], 55), 2: M.mth(t, 'MULTIPLY', rows[2], 2.4)})
    fb = M.noise(t, fv, 1.0, 4, .65)
    f = M.mth(t, 'ADD', M.mth(t, 'MULTIPLY', ringv, .72), M.mth(t, 'MULTIPLY', M.mth(t, 'SUBTRACT', fb.outputs[0], .5), fibre), clamp=True)
    if figure:                                                            # curl across the grain
        cu = M.mth(t, 'SINE', M.mth(t, 'ADD', M.mth(t, 'MULTIPLY', rows[2], 46), M.mth(t, 'MULTIPLY', n1.outputs[0], 12)))
        f = M.mth(t, 'ADD', f, M.mth(t, 'MULTIPLY', cu, figure), clamp=True)
    base = M.mixc(t, f, light, dark)
    tone = M.mixc(t, 1.0, base, M.ramp(t, M.noise(t, co, 1.6, 2, .5), [(.3, (.90, .88, .86)), (.7, (1.06, 1.05, 1.04))]), 'MULTIPLY')
    pores = M.maprange(t, fb.outputs[0], .64, .72)
    b = M.bump(t, M.mth(t, 'ADD', M.mth(t, 'MULTIPLY', f, .4), M.mth(t, 'MULTIPLY', pores, -.6)), .16, .006)
    M.out(t, M.principled(t, color=tone, rough=M.maprange(t, fb.outputs[0], .3, .7, rough - .05, rough + .10), spec=.4, coat=coat, coat_rough=.16, normal=b, sss=.06, sss_r=(1, .5, .25), sss_s=.02)); return m


def materials():
    m = {}
    m['maple'] = wood3d('maple', srgb('#b98350'), srgb('#e9c79a'), (0.1, .05, 1), 13, figure=.05)
    m['maple_h'] = wood3d('maple_h', srgb('#b98350'), srgb('#e9c79a'), (0, 1, .1), 20)
    m['walnut'] = wood3d('walnut', srgb('#5a2c14'), srgb('#b06f3c'), (.05, .1, 1), 13, rough=.34)
    m['walnut2'] = wood3d('walnut2', srgb('#331a0d'), srgb('#7d4b29'), (.2, .1, 1), 17, rough=.36)
    m['wenge'] = wood3d('wenge', srgb('#0d0806'), srgb('#2d1d14'), (.3, 0, 1), 26, rough=.36)
    m['ebony'] = wood3d('ebony', srgb('#050404'), srgb('#1a120d'), (1, .2, .1), 30, rough=.26, coat=.6)
    m['padauk'] = wood3d('padauk', srgb('#7d160d'), srgb('#d8452a'), (.1, 0, 1), 18, rough=.30)
    m['holly'] = wood3d('holly', srgb('#d8cdb6'), srgb('#f6efe0'), (0, .1, 1), 14, fibre=.18)
    m['cherry'] = wood3d('cherry', srgb('#8a3d20'), srgb('#cf7f52'), (.1, .1, 1), 16)
    m['brass'] = M.metal('w_brass', (.84, .60, .26), .16, .08)
    return m


# ------------------------------------------------------------------------------------------------ a jointed wooden hand
class WStyle(H.Style):
    mcp = {'index': (-0.33, 0.48, 0.0), 'middle': (-0.11, 0.54, 0.02), 'ring': (0.11, 0.51, 0.01), 'little': (0.315, 0.42, -0.02)}
    length = {'index': (.50, .33, .27), 'middle': (.55, .36, .28), 'ring': (.51, .34, .27), 'little': (.40, .27, .23)}
    radius = {'index': (.118, .108, .098, .084), 'middle': (.120, .110, .100, .086), 'ring': (.116, .106, .097, .083), 'little': (.102, .093, .086, .074)}
    thumb_root = (-0.25, -0.16, -0.05); thumb_len = (.40, .35, .28); thumb_rad = (.150, .128, .116, .096)
    heel_y = -.30; nails = False


def wood_hand(pose, m, scale=1.0, h=.011, style=None):
    """Every phalanx its own turned piece, a brass pin in each joint."""
    hd = H.Hand(pose, style or WStyle()); root = bl.empty('whand'); st = hd.st
    slab = []
    for n, x in (('index', -.20), ('middle', -.07), ('ring', .07), ('little', .20)):
        slab.append(S.cone((x, -.30, 0), tuple(np.array(st.mcp[n]) - [0, .075, 0]), .145, .118))
    palm = S.union(*slab, k=.13)
    th = hd.j['thumb']; mid = np.array(th[0]) * .5 + np.array(th[1]) * .5
    palm = S.union(palm, S.ellip((.02, .06, -.02), (.36, .36, .125)), k=.10)
    palm = S.union(palm, S.ellip((-.20, -.12, -.06), (.17, .20, .13)), k=.10)
    palm = S.sub(palm, S.ellip((.02, .05, -.36), (.20, .26, .21)), k=.10)
    for n in H.FINGERS:
        palm = S.sub(palm, S.sphere(st.mcp[n], st.radius[n][0] * 1.06), k=.015)
    palm = S.sub(palm, S.sphere(th[0], st.thumb_rad[0] * .98), k=.015)
    o = bl.sculpt('palm', palm, (-.6, -.6, -.35), (.6, .75, .35), h, m['maple_h'], disp=lambda P, N: S.fbm(P * 4, 2, 4) * .006); o.parent = root
    for n in H.FINGERS + ('thumb',):
        p = [np.array(q) for q in hd.j[n]]; r = st.radius[n] if n != 'thumb' else st.thumb_rad
        b = bl.sculpt('kn', S.sphere((0, 0, 0), r[0] * .93), (-.2,) * 3, (.2,) * 3, .012, m['maple_h']); b.location = [float(x) for x in p[0]]; b.parent = root
        for i in range(3):
            a, c = p[i], p[i + 1]; d = (c - a) / np.linalg.norm(c - a); L = np.linalg.norm(c - a); ra, rc = r[i], r[i + 1]
            f = S.cone(tuple(a + d * ra * .62), tuple(c - d * rc * (.62 if i < 2 else .0)), ra * .99, rc * (1.0 if i < 2 else .98))
            mid = (a + c) / 2; f = S.union(f, S.ellip(tuple(mid), (ra * .90, ra * .90, L * .36), S.frame(d)), k=.05)
            f = S.sub(f, S.sphere(tuple(a), ra * .80), k=.012)
            if i < 2:
                f = S.sub(f, S.sphere(tuple(c), rc * .80), k=.012)
            lo, hi = np.minimum(a, c) - .16, np.maximum(a, c) + .16
            o = bl.sculpt('phal', f, lo, hi, h, m['maple_h']); o.parent = root
            if i < 2:                                                     # the ball in the joint, and its pin
                b = bl.sculpt('ball', S.sphere((0, 0, 0), rc * .74), (-.15,) * 3, (.15,) * 3, .011, m['cherry']); b.location = [float(x) for x in c]; b.parent = root
                dn = np.array(hd.dors[n][i]); sd = np.cross(d, dn); sd /= np.linalg.norm(sd)
                pin = bl.lathe('pin', [(.001, rc * .99), (rc * .20, rc * .97), (rc * .22, rc * .90), (rc * .22, -rc * .90), (rc * .20, -rc * .97), (.001, -rc * .99)][::-1], m['brass'], seg=16); pin.rotation_euler = Matrix(S.frame(sd).tolist()).to_euler(); pin.location = [float(x) for x in c]; pin.parent = root
    w = bl.sculpt('wristball', S.sphere((0, -.40, 0), .165), (-.3, -.7, -.3), (.3, -.1, .3), .014, m['cherry']); w.parent = root
    w = bl.sculpt('wristpeg', S.sub(S.cone((0, -.52, 0), (0, -.95, 0), .185, .205), S.sphere((0, -.40, 0), .172), k=.01), (-.35, -1.2, -.35), (.35, -.30, .35), .014, m['maple_h']); w.parent = root
    root.scale = (scale,) * 3
    return root, hd


# ------------------------------------------------------------------------------------------------ head
NEUT = dict(lid_r=.60, lid_l=.60, low_r=.12, low_l=.12, brow_r=.0, brow_l=.0, tilt_r=0., tilt_l=0., jaw=.0, mous=.0, mouse_skew=.0, gaze=(0., 0.), nose=1.0)
WEXPR = dict(
    oath=dict(lid_r=.56, lid_l=.66, brow_r=.10, brow_l=.45, tilt_l=-.12, mous=.35),
    smug=dict(lid_r=.42, lid_l=.48, brow_r=.05, brow_l=.30, mous=.45, mouse_skew=.2),
    beam=dict(wide=.6, lid_r=.62, lid_l=.62, low_r=.85, low_l=.85, brow_r=.35, brow_l=.40, jaw=.55, mous=.9),
    outrage=dict(wide=.2, lid_r=1.0, lid_l=1.0, low_r=0, low_l=0, brow_r=-.05, brow_l=-.02, tilt_r=1.0, tilt_l=1.0, jaw=.9, mous=-.7),
    innocent=dict(lid_r=.98, lid_l=.98, low_r=0, low_l=0, brow_r=.75, brow_l=.75, tilt_r=-.8, tilt_l=-.8, gaze=(0, .45), mous=.2),
    caught=dict(lid_r=1.06, lid_l=1.04, low_r=0, low_l=0, brow_r=.9, brow_l=.7, tilt_r=-1.0, tilt_l=-.8, gaze=(.5, -.05), jaw=.30, wide=1.0, mous=-.45, mouse_skew=.6),
    sideeye=dict(lid_r=.48, lid_l=.62, brow_r=-.2, brow_l=.55, tilt_r=.3, gaze=(.62, 0), mouse_skew=.5),
    laugh=dict(wide=.5, lid_r=.62, lid_l=.62, low_r=1.15, low_l=1.15, brow_r=.5, brow_l=.45, jaw=1.2, mous=1.0),
    touched=dict(lid_r=.55, lid_l=.55, low_r=.45, low_l=.45, brow_r=.45, brow_l=.45, tilt_r=-1.1, tilt_l=-1.1, gaze=(-.1, .25), mous=-.5),
    oh=dict(wide=-.9, lid_r=1.04, lid_l=1.04, low_r=0, low_l=0, brow_r=.95, brow_l=.9, jaw=.7, mous=.0),
)
ER = .172
EC = {'r': v3(-.200, -.372, .205), 'l': v3(.196, -.368, .222)}


def eye_mat():
    m, t = M.new('weye'); co = M.coord(t); nv = M.nd(t, 'ShaderNodeVectorMath', {0: co}, operation='NORMALIZE'); d = M.nd(t, 'ShaderNodeVectorMath', {0: nv, 1: (0, -1, 0)}, operation='DOT_PRODUCT').outputs['Value']
    sh = M.noise(t, co, 12, 4, .6, 1.5); base = M.mixc(t, sh.outputs[0], srgb('#efe6d6'), srgb('#fffaf0'))
    base = M.mixc(t, M.maprange(t, d, .845, .855).outputs[0], base, srgb('#8a5a22')); base = M.mixc(t, M.maprange(t, d, .915, .925).outputs[0], base, (.006, .005, .005))
    M.out(t, M.principled(t, color=base, rough=.12, spec=.5, coat=1.0, coat_rough=.02)); return m


def head(E, m, h=.013):
    """A turned egg with everything else let into it. Local: the neck joint is at (0, 0, -.62)."""
    e = dict(NEUT); e.update(WEXPR[E] if isinstance(E, str) else E); root = bl.empty('whead')

    def keep(o): o.parent = root; return o
    f = S.ellip((0, .03, .16), (.485, .500, .600)); f = S.union(f, S.ellip((.004, -.02, -.28), (.400, .410, .440)), k=.30)
    ck = max(e['mous'], 0)
    for s in (-1, 1):
        f = S.union(f, S.ellip((s * .270, -.330, -.075 + .05 * ck), (.140, .120, .120 + .02 * ck)), k=.12)
    for k, c in EC.items():
        f = S.sub(f, S.ellip(c + v3(0, -.13, 0), (.185, .12, .175)), k=.07)
    oc, sm, wd, sk = e['jaw'], e['mous'], e.get('wide', 0.0), e['mouse_skew'] * .06
    w = .150 + .070 * wd + .03 * max(sm, 0); mz = -.340 - .01 * oc; lowz = mz - .012 - .190 * oc
    f = S.union(f, S.ellip((.01, -.300, -.575 - .10 * oc), (.175, .120, .105)), k=.10)                      # a knob of a chin
    cl, cr = v3(w + sk, -.345, mz + .060 * sm + .03 * e['mouse_skew']), v3(-w + sk, -.345, mz + .060 * sm - .03 * e['mouse_skew']); hole = None
    if oc > .05:
        hole = S.ellip((sk, -.385, (mz + lowz) / 2), (w * .92, .17, max((mz - lowz) * .55 + .010, .02))); f = S.sub(f, hole, k=.018)
    else:
        f = S.sub(f, S.tube(S.bez(cr, v3(sk, -.470, mz - .030 - .035 * sm), cl, n=14), [.005 + .010 * np.sin(np.pi * t) for t in np.linspace(0, 1, 14)]), k=.016)
    for s, dz in ((-1, .0), (1, -.02)):                                                   # half-moon ears
        R = S.euler(0, s * 8, s * 20); c = v3(s * .470, .06, .04 + dz)
        f = S.union(f, S.sub(S.ellip(c, (.056, .135, .185), R), S.ellip(c + R @ v3(s * .058, -.02, .01), (.046, .085, .120), R), k=.03), k=.03)
    skull = f
    for k, c in EC.items():                                                               # lids
        o, lo = e['lid_' + k], e['low_' + k]; s = -1 if k == 'r' else 1; ang = np.radians(-58 * (1 - o) + 47 * o); tl = e['tilt_' + k]
        n = S.euler(0, -s * (tl * 14 + 4), 0) @ v3(0, np.sin(ang), np.cos(ang)); n /= np.linalg.norm(n); sh = S.shell(S.sphere(c, ER + .042), .040)
        ul = S.inter(sh, S.halfspace(-n, float(-(c @ n))), k=.022); al = np.radians(-46 + 50 * lo); q = S.euler(0, s * 5, 0) @ v3(0, -np.sin(al), -np.cos(al)); q /= np.linalg.norm(q)
        ll = S.inter(S.shell(S.sphere(c, ER + .036), .034), S.halfspace(-q, float(-(c @ q))), k=.018)
        lids = S.inter(S.union(ul, ll, k=.008), S.halfspace((0, 1, 0), float(c[1]) + .12)); skull = S.sub(S.union(skull, lids, k=.016), S.sphere(c, ER + .003))

    def knife(P, N):
        d1, d2 = S.worley(P * 4.6 + 3.1, 5); return -np.clip(d1, 0, .7) * .007 + S.fbm(P * 5, 2, 2) * .002
    keep(bl.sculpt('wskull', skull, (-.75, -.75, -1.0), (.75, .75, .95), h, m['maple'], disp=knife))
    if hole is not None:
        keep(bl.sculpt('wmouth_in', S.inter(S.grow(hole, .006), S.halfspace((0, -1, 0), .315), k=.01), (-.45, -.60, -.85), (.45, .1, -.1), .011, m['wenge']))
        keep(bl.sculpt('wteeth', S.inter(S.box((sk, -.345, mz + .004), (w * .72, .06, .026), .010), S.ellip((sk, -.235, mz), (w * .95, .155, .2))), (-.4, -.6, -.6), (.4, .0, -.1), .007, m['holly']))
        if oc > .4:
            keep(bl.sculpt('wtongue', S.ellip((sk, -.305, lowz + .042), (w * .50, .08, .034)), (-.4, -.6, -.9), (.4, .0, -.2), .009, m['padauk']))
    for s in (-1, 1):                                                                     # cheeks: discs of red wood, let in flush
        c = v3(s * .305, -.335, -.110 + .05 * ck); nn = S.grad(skull, c.reshape(1, 3), .01)[0]; d0 = float(skull(c.reshape(1, 3))[0]); p = c - nn * d0
        disc = S.inter(S.grow(skull, .004), S.cone(tuple(p - nn * .06), tuple(p + nn * .06), .078), k=.004); keep(bl.sculpt('wcheek', disc, p - .13, p + .13, .006, m['cherry']))
    em = eye_mat()
    for k, c in EC.items():
        th = np.linspace(.001, np.pi - .001, 48); o = bl.lathe('weye', [(ER * np.sin(a), ER * np.cos(a)) for a in th[::-1]], em, seg=64); o.location = [float(x) for x in c]; g = e['gaze']; o.rotation_euler = (-g[1], 0, g[0] + (.05 if k == 'r' else -.05)); keep(o)
    # the nose: a long turned peg, two rings, set in a collar
    L = .66 * e['nose']; pr = [(.001, L + .002), (.034, L - .004), (.056, L - .022), (.064, L - .055), (.058, L * .74), (.066, L * .45), (.082, L * .22), (.074, L * .205), (.074, L * .185), (.092, L * .17), (.104, .045), (.096, .035), (.096, .020), (.112, .012), (.116, -.06)]
    o = bl.lathe('wnose', pr[::-1], m['cherry'], seg=64); o.rotation_euler = (math.radians(100), 0, math.radians(4)); o.location = (.004, -.420, .020); keep(o)
    for k, s in (('r', -1), ('l', 1)):
        bb, tl = e['brow_' + k], e['tilt_' + k]; z = .425 + .115 * bb
        p = S.catmull([(s * .060, -.470, z - .005 - .095 * tl), (s * .185, -.478, z + .040 - .01 * tl), (s * .310, -.415, z + .034 + .03 * tl), (s * .400, -.315, z - .030 + .08 * tl)], 8)
        fb = S.tube(p, np.interp(np.linspace(0, 1, len(p)), [0, .3, .7, 1], [.036, .050, .040, .014])); keep(bl.sculpt('wbrow', fb, np.min(p, 0) - .08, np.max(p, 0) + .08, .0075, m['ebony'], disp=lambda P, N: .003 * np.sin((P[:, 0] * s + P[:, 2] * .6) * 100)))
        u = .13 * e['mous'] + s * .03 * e['mouse_skew']
        p = S.catmull([(s * .014, -.470, -.205), (s * .130, -.470, -.240 + .1 * u), (s * .270, -.410, -.245 + .5 * u), (s * .400, -.310, -.205 + 1.1 * u), (s * .470, -.275, -.110 + 1.5 * u), (s * .465, -.285, -.040 + 1.6 * u)], 8)
        fm = S.tube(p, np.interp(np.linspace(0, 1, len(p)), [0, .25, .55, .8, 1], [.034, .062, .046, .024, .010])); keep(bl.sculpt('wmous', fm, np.min(p, 0) - .09, np.max(p, 0) + .09, .0075, m['ebony'], disp=lambda P, N: .003 * np.sin((P[:, 2] * 1.0 - P[:, 0] * s * .35) * 120)))
    # side hair, and a bowler turned from one block, a little too small for him
    sh = S.inter(S.grow(S.ellip((0, .03, .16), (.485, .500, .600)), .038), S.box((0, .20, .20), (.7, .42, .24), .05), k=.04); keep(bl.sculpt('whair', sh, (-.8, -.4, -.2), (.8, .8, .6), .011, m['ebony'], disp=lambda P, N: .008 * np.sin((P[:, 1] * 1.0 + P[:, 2] * .55) * 60)))
    hp = [(.001, .470), (.12, .462), (.24, .430), (.325, .365), (.365, .270), (.372, .160), (.372, .030), (.378, .000), (.50, -.022), (.555, .010), (.575, .045), (.590, .040), (.580, -.012), (.520, -.052), (.36, -.050), (.30, -.02), (.001, -.02)]
    hat = bl.lathe('what', hp[::-1], m['ebony'], seg=96); hb = bl.lathe('wband', [(.381, .012), (.385, .020), (.382, .100), (.376, .108)], m['padauk'], seg=96)
    for o in (hat, hb):
        o.location = (.015, .030, .610 + .10 * max(0, e['brow_r'] + e['brow_l'] - 1.2)); o.rotation_euler = (math.radians(-9), math.radians(6), 0); keep(o)
    return root, e


# ------------------------------------------------------------------------------------------------ body
def limb_piece(a, b, ra, rb, m, root, cup=True, waist=.10, h=.012, name='limb'):
    """A turned spindle between two ball joints."""
    a, b = np.array(a, float), np.array(b, float); d = (b - a) / np.linalg.norm(b - a); L = np.linalg.norm(b - a)
    f = S.cone(tuple(a + d * ra * .70), tuple(b - d * rb * .70), ra, rb)
    f = S.union(f, S.ellip(tuple(a * .62 + b * .38), (ra * (1 + waist), ra * (1 + waist), L * .30), S.frame(d)), k=.08)
    if cup:
        f = S.sub(S.sub(f, S.sphere(tuple(a), ra * .90), k=.012), S.sphere(tuple(b), rb * .92), k=.012)
    for q in (.16, .84):                                                  # a cut line near each end
        c = a + d * L * q; f = S.sub(f, S.torus(tuple(c), (ra + (rb - ra) * q) * 1.02, .007, S.frame(d)), k=.010)
    o = bl.sculpt(name, f, np.minimum(a, b) - max(ra, rb) * 1.5, np.maximum(a, b) + max(ra, rb) * 1.5, h, m); o.parent = root; return o


def ball(p, r, m, root):
    o = bl.sculpt('ball', S.sphere((0, 0, 0), r), (-r * 1.2,) * 3, (r * 1.2,) * 3, r / 14, m); o.location = [float(x) for x in p]; o.parent = root; return o


def build(E='oath', root=None, detail=1.0, headrot=(-3, 2, 9), face_mirror=(.75, .66, .25), hs=.38, mirror_at=None):
    m = materials(); outer = root or bl.empty('woodman'); info = {}; d = 1 / detail
    root = bl.empty('woodman_in', (0, 0, .24)); root.parent = outer                 # the feet stand on z = 0

    def keep(o): o.parent = root; return o
    # torso: a tall tapered block, square shoulders, carved hollow at the waist
    tor = S.union(S.box((0, 0, 1.92), (.410, .215, .165), .14), S.ellip((0, -.04, 1.66), (.335, .255, .34)), k=.22)
    tor = S.union(tor, S.ellip((0, -.01, 1.24), (.275, .215, .26)), k=.16); sk = S.move(S.scale3(S.cone((0, 0, .98), (0, 0, 1.28), .340, .262), (1, .80, 1)), (0, 0, 0)); tor = S.union(tor, sk, k=.10)
    base = tor
    cut = G.smooth_poly([(.0, 1.40), (.040, 1.30), (.12, 1.10), (.20, .90), (-.20, .90), (-.12, 1.10), (-.040, 1.30)], 1) if False else np.array([(0, 1.36), (.030, 1.25), (.10, 1.08), (.17, .80), (-.17, .80), (-.10, 1.08), (-.030, 1.25)])
    from d1.frank_body import extr
    j = S.inter(tor, S.box((0, 0, 1.62), (.8, .5, .60), .03), k=.02); j = S.sub(j, extr(cut, -1, .0), k=.015)
    vop = np.array([(.150, 2.2), (.135, 2.02), (.012, 1.44), (0, 1.41), (-.012, 1.44), (-.135, 2.02), (-.150, 2.2)]); j = S.sub(j, extr(vop, -1, -.02), k=.012)

    def chis(P, N):
        d1, d2 = S.worley(P * v3(3.4, 3.4, 2.0) + 1.7, 9); return -np.clip(d1, 0, .7) * .012
    keep(bl.sculpt('wjacket', j, (-.7, -.45, .95), (.7, .45, 2.3), .011 * d, m['walnut'], disp=chis))
    keep(bl.sculpt('wshirt', S.inter(S.grow(base, -.022), S.box((0, -.1, 1.75), (.17, .4, .42), .02)), (-.3, -.5, 1.2), (.3, .2, 2.2), .012 * d, m['holly']))
    keep(bl.sculpt('whips', S.inter(S.grow(base, -.030), S.box((0, 0, 1.08), (.4, .4, .18), .05)), (-.5, -.4, .8), (.5, .4, 1.4), .013 * d, m['walnut2']))
    drop0 = None
    for s in (-1, 1):
        lap = np.array([(.014, 1.40), (.066, 1.53), (.118, 1.80), (.140, 2.03), (.205, 2.02), (.245, 1.965), (.222, 1.915), (.318, 1.880), (.275, 1.70), (.170, 1.52), (.060, 1.40)]) * [s, 1]
        V, Q, xz, drop0 = G.conform(base, lap, start=-1.0, offset=.004, thick=.026, h=.008 * d); keep(bl.make_mesh('wlapel', V, Q, m['wenge'], uv=xz))
        pk = np.array([(.130, 1.205), (.275, 1.195), (.280, 1.140), (.132, 1.150)]) * [s, 1]; V, Q, xz, _ = G.conform(base, pk, start=-1.0, offset=.002, thick=.016, h=.008 * d); keep(bl.make_mesh('wpocket', V, Q, m['wenge'], uv=xz))
    for pts in ([(.170, 1.745), (.185, 1.83), (.215, 1.765)], [(.195, 1.745), (.228, 1.845), (.262, 1.755)]):
        V, Q, xz, _ = G.conform(base, pts, start=-1.0, offset=.006, thick=.016, h=.006 * d); keep(bl.make_mesh('wsq', V, Q, m['padauk'], uv=xz))
    tie = np.array([(0, 2.02), (.048, 2.005), (.034, 1.945), (.056, 1.60), (0, 1.47), (-.056, 1.60), (-.034, 1.945), (-.048, 2.005)]); V, Q, xz, _ = G.conform(S.grow(base, -.022), tie, start=-1.0, offset=.004, thick=.026, h=.007 * d); keep(bl.make_mesh('wtie', V, Q, m['padauk'], uv=xz))
    for s in (-1, 1):                                                     # collar points
        cp = np.array([(.0, 2.030), (.030, 2.085), (.120, 2.110), (.112, 2.010), (.050, 1.965)]) * [s, 1]; V, Q, xz, _ = G.conform(S.grow(base, -.016), cp, start=-1.0, offset=.006, thick=.020, h=.006 * d); keep(bl.make_mesh('wcol', V, Q, m['holly'], uv=xz))
    for z in (1.345, 1.225):
        p, n = drop0([(.0, z)]); o = bl.lathe('wbtn', [(.001, .020), (.020, .018), (.030, .008), (.028, 0)][::-1], m['brass'], seg=32); o.rotation_euler = Matrix(S.frame(n[0]).tolist()).to_euler(); o.location = [float(x) for x in p[0] - n[0] * .002]; keep(o)
    # neck: a turned spindle with rings
    nk = [(.001, 2.56), (.085, 2.56), (.112, 2.52), (.098, 2.48), (.108, 2.43), (.084, 2.40), (.078, 2.30), (.098, 2.26), (.108, 2.21), (.092, 2.18), (.100, 2.12), (.16, 2.07), (.18, 2.03), (.001, 2.03)]
    keep(bl.lathe('wneck', nk[::-1], m['maple'], seg=64))
    # arms
    shr = .140
    arms = {'l': [(.500, .0, 1.975), (.930, .12, 1.44), (.150, .56, 1.20)], 'r': [(-.500, .0, 1.975), (-.900, -.08, 1.62), (-.960, -.26, 2.20)]}
    for k, s in (('l', 1), ('r', -1)):
        a, b, c = [np.array(q, float) for q in arms[k]]
        ball(a, .120, m['walnut2'], root); limb_piece(a, b, .138, .112, m['walnut'], root, h=.011 * d, name='uarm'); ball(b, .098, m['walnut2'], root); limb_piece(b, c, .114, .094, m['walnut'], root, h=.011 * d, name='farm')
        dd = (c - b) / np.linalg.norm(c - b); cf = bl.lathe('wcuff', [(.080, -.02), (.106, -.015), (.110, .05), (.084, .055)], m['holly'], seg=48); cf.rotation_euler = Matrix(S.frame(dd).tolist()).to_euler(); cf.location = [float(x) for x in c - dd * .075]; keep(cf)
        pose, Y, fc = ('cross', np.array([-.42, .10, .90]), np.array(face_mirror)) if k == 'l' else ('oath', np.array([.10, -.05, 1.0]), np.array([.06, -1, -.05]))
        if mirror_at is not None and k == 'l':                    # the palm looks straight at the mirror
            fc = np.asarray(mirror_at, float) - np.array([0, 0, .24]) - (c + np.array([0, .02, .20])); fc /= np.linalg.norm(fc); z_ = np.array([0, 0, 1.0]); y_ = z_ - (z_ @ fc) * fc; y_ /= np.linalg.norm(y_); Y = y_ * np.cos(.12) - np.cross(y_, fc) * np.sin(.12)
        hr, hdj = wood_hand(pose, m, hs); Y = Y / np.linalg.norm(Y); fc = fc - (fc @ Y) * Y; fc /= np.linalg.norm(fc); X = np.cross(Y, -fc); R = np.stack([X, Y, -fc], 1); Mx = Matrix(R.tolist()).to_4x4()
        if k == 'l': Mx = Mx @ Matrix.Diagonal((-1, 1, 1, 1))
        Mx = Matrix.Translation([float(x) for x in c]) @ Mx @ Matrix.Scale(hs, 4) @ Matrix.Translation((0, .40, 0)); hr.scale = (1, 1, 1); hr.matrix_world = Mx; keep(hr); info['hand_' + k] = Mx
    # legs: long tapered dowels, knee balls, carved shoes
    for s in (-1, 1):
        fw = -.06 if s > 0 else .06; hip, kn, an = np.array([s * .150, 0, .98]), np.array([s * .200, -.03 + fw * .6, .42]), np.array([s * .175, fw, -.14])
        ball(hip, .118, m['walnut2'], root); limb_piece(hip, kn, .142, .112, m['walnut2'], root, h=.011 * d, waist=.06, name='thigh'); ball(kn, .098, m['walnut2'], root); limb_piece(kn, an, .110, .076, m['walnut2'], root, h=.011 * d, waist=.10, name='shin'); ball(an, .054, m['cherry'], root)
        f0 = S.union(S.ellip((0, -.13, .055), (.098, .210, .068)), S.ellip((0, .03, .065), (.086, .105, .074)), S.ellip((0, -.27, .060), (.088, .110, .062)), k=.06); f0 = S.inter(f0, S.halfspace((0, 0, -1), -.004), k=.01); f0 = S.sub(f0, S.torus((0, -.10, .034), .16, .0045, None), k=.008)
        keep(bl.sculpt('wshoe', S.move(f0, (an[0], an[1] + .02, -.24), S.euler(0, 0, s * 30)), (-.6, -.65, -.26), (.6, .35, .05), .0095 * d, m['cherry'] if False else m['wenge']))
    hr, e = head(E, m, .0125 * d); hr.location = (0, -.01, 2.93); hr.scale = (.80,) * 3; hr.rotation_euler = [math.radians(a) for a in headrot]; keep(hr)
    info['head'] = hr
    for k in ('hand_l', 'hand_r'):
        info[k] = Matrix.Translation((0, 0, .24)) @ info[k]
    return outer, info
