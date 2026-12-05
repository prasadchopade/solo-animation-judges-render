# Direction 1, the Friday robber: the young officer, assembled. Tall and gangly: a long neck, narrow sloping shoulders, long arms
# with big bony hands that come out of sleeves a little too short, long legs in trousers a little too short, big boots.
#   on duty:  a navy uniform with plain buttons (no badge, crest, force name, number or insignia of any kind), a white shirt and a
#             black tie, a plain peaked cap he can take off, a small black notebook.
#   off duty: a chunky green jumper, brown cords, the bandit mask he knitted himself (crooked, tied at the back with odd bits of
#             yarn), a banana held like a pistol, and her mug, steaming, hidden behind his back.
# Units: the theatre's (feet on z = 0, facing -Y). The top of his head is at about 4.0 (Frank is 3.3, she is 2.2).
# The shapes are numpy (they preview outside Blender); build() makes the Blender objects.
import numpy as np, math
from jl import sdf as S, garment as G, hand as H
from jl.sdf import srgb, v3, F
from . import officer_head as OH
try:
    import bpy
    from mathutils import Matrix, Vector
    from jl import bl, mats as M, wool as W
    from jl.skin import skin_paint, clay_disp as hand_disp
    from . import frank
except ImportError:                                                     # outside Blender: shapes only
    bpy = None

HS = .58                                 # head units -> theatre units
HEAD = np.array([0, -.035, 3.30])        # the head's centre when he stands: tall in the legs, not the neck
NECK = np.array([0, .035, 2.74])         # he nods and tilts from here
SH = np.array([.440, .05, 2.53])         # his left shoulder joint (the right is the mirror)
JG = .056                                # the jumper's stitch: chunky
COLS = dict(navy_d='#121a2d', navy_l='#26314f', shirt='#f2efe8', jumper='#d4c29e', jumper2='#a58d63', jumper3='#efe5cf', cord_d='#5e3f25', cord_l='#87603c',
            sock='#3b3c43', shoe='#3a2214', hair_d='#4a3020', hair_l='#9a7150', brow_d='#4a3424', brow_l='#7d5a3e')


# ------------------------------------------------------------------------------------------------ small shape helpers
def sym(half):
    h = np.asarray(half, float); return np.vstack([h, (h * [-1, 1])[::-1]])


def extr(poly, y0, y1, r=0.0):
    poly = np.asarray(poly, float)

    def f(P):
        d = G.polydist(P[:, [0, 2]].astype(float), poly).astype(F)
        e = np.abs(P[:, 1] - (y0 + y1) / 2) - (y1 - y0) / 2
        q = np.stack([d, e], 1)
        return (np.minimum(q.max(1), 0) + np.sqrt((np.maximum(q, 0) ** 2).sum(1)) - F(r)).astype(F)
    return f


def cyl_uv(r=.5, c=(0, .04)):
    return lambda P, N: np.stack([np.arctan2(P[:, 0] - c[0], -(P[:, 1] - c[1])) * r, P[:, 2]], 1)


# ------------------------------------------------------------------------------------------------ the figure under the clothes
def figure(shrug=0.0, hunch=0.0):
    f = S.ellip((0, .025, 2.31), (.372, .238, .360))                    # a narrow chest
    f = S.union(f, S.ellip((0, .050, 1.97), (.318, .214, .320)), k=.20)   # a long waist
    f = S.union(f, S.ellip((0, .065, 1.67), (.345, .232, .225)), k=.18)   # hips
    for s in (-1, 1):
        f = S.union(f, S.sphere((s * (.395 - .015 * shrug - .012 * hunch), .052 - .060 * hunch, 2.50 + .075 * shrug - .015 * hunch), .142), k=.20)    # sloping shoulders (up in a shrug, forward in a hunch)
    f = S.union(f, S.cone((0, .060, 2.50), (0, .052, 2.68), .168, .162), k=.10)                  # the neck, up to the collar
    return f


# ------------------------------------------------------------------------------------------------ arms: where they go for each pose
def arm_path(side, pose, shrug=0.0, hunch=0.0):
    """Shoulder to wrist, in theatre units; side +1 = his left (picture right)."""
    s = side; sh = SH * [s, 1, 1] + np.array([0, -.060 * hunch, .075 * shrug - .015 * hunch])
    if pose == 'hang':
        return [sh, (s * .528, .070, 2.24), (s * .560, .072, 1.95), (s * .556, .030, 1.67), (s * .546, -.010, 1.45)]
    if pose == 'book':                                                  # the notebook, held at his waist
        return [sh, (s * .540, .085, 2.24), (s * .565, .060, 1.96), (s * .430, -.140, 1.86), (s * .265, -.300, 1.83)]
    if pose in DROP:                                                    # the banana, out to his right at shoulder height, the arm a little bent
        pts = [sh, (s * .580, -.020, 2.43), (s * .720, -.090, 2.32), (s * .840, -.190, 2.37), (s * .950, -.290, 2.42)]
        if DROP[pose]:                                                  # lowered: the whole arm swung down from the shoulder
            Rd = drop_rot(s, DROP[pose]); pts = [sh] + [sh + Rd @ (np.asarray(p, float) - sh) for p in pts[1:]]
        return pts
    if pose == 'watch':                                                 # the forearm up across his chest, the watch toward his eyes
        return [sh, (s * .555, .010, 2.30), (s * .520, -.170, 2.10), (s * .330, -.340, 2.20), (s * .130, -.430, 2.27)]
    if pose == 'behind':                                                # her mug, hidden behind his back
        return [sh, (s * .560, .140, 2.25), (s * .600, .300, 1.99), (s * .430, .505, 1.86), (s * .240, .580, 1.83)]
    raise ValueError(pose)


POSES = dict(duty=dict(l='book', r='hang'), off=dict(l='behind', r='pistol'), bust=dict(l='hang', r='hang'))
DROP = dict(pistol=0.0, pistol_aim=12.0, pistol_low=24.0, pistol_down=64.0)   # pistol_aim: level at a small woman's chest              # the banana arm: aimed, lowered a little, down by his side


def drop_rot(side, deg):
    """Swings the banana arm down by deg about the shoulder (the axis across his aim)."""
    A = np.array([side * .86, -.48, 0.0]); A /= np.linalg.norm(A); ax = np.cross(A, (0, 0, 1.0)); ax /= np.linalg.norm(ax)
    Rd = np.asarray(S.rot(ax, deg), float)
    return Rd if (Rd @ A)[2] < 0 else np.asarray(S.rot(ax, -deg), float)
COUGH_T = np.array([-.15, .35, -.73])     # the face of his fist (curled fingers, the thumb across them): it covers his lips


class HandStyle(H.Style):
    """His hands: long bony fingers, big knuckles; a young man's hands, too big for his wrists."""
    length = {'index': (.50, .33, .26), 'middle': (.55, .36, .27), 'ring': (.50, .34, .26), 'little': (.40, .27, .22)}
    radius = {'index': (.125, .114, .104, .092), 'middle': (.129, .118, .107, .094), 'ring': (.123, .112, .102, .090), 'little': (.108, .098, .089, .079)}
    thumb_len = (.44, .35, .28)
    thumb_rad = (.180, .146, .130, .104)
    wrist = (.235, .205, -1.25, .74)
    knuckle = 1.15
    plump = .95


def hand_pose(kind):
    if kind == 'pistol':                                                # three fingers round it, the index along it, the thumb up like a hammer
        p = dict(H.P_GRIP); p['index'] = (-2, 3, 5, 2); p['thumb'] = (74, -4, -8, -14, (0.75, 0.4, -0.5)); return p
    if kind == 'book':
        p = H.mixpose(H.P_GRIP, H.P_REST, .45); p['thumb'] = (40, 8, 4, 2, (0.75, 0.4, -0.5)); return p
    if kind == 'tray':
        p = H.mixpose(H.P_REST, H.P_OPEN, .35); return p
    if kind == 'cough':                                                 # a loose, polite fist
        return H.mixpose(H.P_GRIP, H.P_FIST, .55)
    if kind == 'wrap':                                                  # round a big mug: the fingers curled round its body, the thumb up its side
        p = H.mixpose(H.P_REST, H.P_GRIP, .40); p['thumb'] = (58, 14, 8, 6, (0.75, 0.4, -0.5)); return p
    if kind == 'hang':                                                  # relaxed, fingers together
        return dict(index=(-3, 18, 26, 14), middle=(0, 22, 30, 17), ring=(3, 26, 34, 19), little=(7, 28, 36, 21), thumb=(36, 22, 12, 12, (0.75, 0.35, -0.55)))
    return H.P_REST


# ------------------------------------------------------------------------------------------------ the uniform's shapes
OPEN = sym([(.200, 2.80), (.178, 2.60), (.118, 2.36), (.040, 2.150), (.012, 2.112), (.012, 1.62), (.030, 1.54), (.060, 1.46)])
LAPEL = [(.016, 2.112), (.060, 2.22), (.115, 2.38), (.158, 2.55), (.178, 2.66), (.200, 2.735), (.262, 2.712), (.278, 2.650), (.236, 2.625),
         (.300, 2.585), (.270, 2.455), (.190, 2.290), (.080, 2.130)]


def jacket_form(b):
    skirt = S.move(S.scale3(S.cone((0, 0, 1.44), (0, 0, 1.96), .408, .368), (1.0, .70, 1)), (0, .065, 0))
    return S.union(S.grow(b, .052), S.inter(skirt, S.halfspace((0, 0, 1), 1.96)), k=.10)


def jacket_f(jo):
    def hem(P):
        a = np.arctan2(P[:, 0], -P[:, 1]); return -(P[:, 2] - (1.500 + .012 * np.sin(a * 3 + .6) + .008 * np.sin(a * 7))).astype(F)
    cut = extr(OPEN, -1.4, .10)
    nh = S.cone((0, .05, 2.66), (0, .06, 3.2), .200, .215)
    return lambda P: S.smax(S.smax(S.smax(S.smax(jo(P), hem(P), .020), -cut(P), .022), -nh(P), .02), P[:, 2] - np.float32(2.83), .02)


# ------------------------------------------------------------------------------------------------ Blender: materials
def knit_mat(name, g):
    """Hand-knitted wool: colour from the paint ('Col'), V stitches from the knit coordinates ('uv2'), the yarn's twist, sheen."""
    m, t = M.new(name)
    col = M.attr(t, 'Col')
    sp = M.nd(t, 'ShaderNodeSeparateXYZ', {0: M.attr(t, 'uv2', 'Vector')})
    u = M.mth(t, 'DIVIDE', sp.outputs[0], g); v = M.mth(t, 'DIVIDE', sp.outputs[1], g * .74)
    ac = M.mth(t, 'ABSOLUTE', M.mth(t, 'SUBTRACT', M.mth(t, 'FRACT', u), .5))
    r = M.mth(t, 'SUBTRACT', M.mth(t, 'FRACT', M.mth(t, 'ADD', v, M.mth(t, 'MULTIPLY', ac, 1.15))), .5)
    a = M.mth(t, 'DIVIDE', M.mth(t, 'ABSOLUTE', M.mth(t, 'SUBTRACT', ac, .25)), .25)
    l1 = M.mth(t, 'MAXIMUM', M.mth(t, 'SUBTRACT', 1.0, M.mth(t, 'MULTIPLY', a, a)), 0.0)
    l2 = M.mth(t, 'MAXIMUM', M.mth(t, 'SUBTRACT', 1.0, M.mth(t, 'POWER', M.mth(t, 'DIVIDE', M.mth(t, 'ABSOLUTE', r), .52), 2.2)), 0.0)
    leg = M.mth(t, 'POWER', M.mth(t, 'MULTIPLY', l1, l2), .7)
    ply = M.mth(t, 'SINE', M.mth(t, 'MULTIPLY', M.mth(t, 'ADD', r, M.mth(t, 'MULTIPLY', ac, 1.6)), 18.0))
    h = M.mth(t, 'ADD', leg, M.mth(t, 'MULTIPLY', M.mth(t, 'MULTIPLY', ply, leg), .14))
    co = M.coord(t)
    b = M.bump(t, h, .55, .010)
    b = M.bump(t, M.noise(t, co, 140, 4, .7), .28, .003, b)
    shade = M.maprange(t, leg, 0, 1, .76, 1.04)
    base = M.mixc(t, 1.0, col, M.nd(t, 'ShaderNodeCombineColor', {0: shade, 1: shade, 2: shade}).outputs[0], 'MULTIPLY')
    M.out(t, M.principled(t, color=base, rough=.90, spec=.18, sheen=.65, sheen_rough=.35, sheen_tint=(1, .97, .95), normal=b, sss=.05, sss_r=(1, .4, .3), sss_s=.01))
    return m


def cord_mat(name, c1, c2, wale=.024):
    """Corduroy: soft ridges running down the leg ('uv2' u goes round it), pale on their tops."""
    m, t = M.new(name); sp = M.nd(t, 'ShaderNodeSeparateXYZ', {0: M.attr(t, 'uv2', 'Vector')}); co = M.coord(t)
    w = M.mth(t, 'SINE', M.mth(t, 'MULTIPLY', sp.outputs[0], math.pi / wale))
    rid = M.mth(t, 'MULTIPLY', w, w)
    base = M.mixc(t, rid, c1, c2)
    base = M.mixc(t, 1.0, base, M.ramp(t, M.noise(t, co, 3, 3, .6), [(.3, (.85, .85, .86)), (.7, (1.08, 1.06, 1.04))]), 'MULTIPLY')
    b = M.bump(t, rid, .45, .010); b = M.bump(t, M.noise(t, co, 120, 3, .7), .25, .003, b)
    M.out(t, M.principled(t, color=base, rough=.92, spec=.12, sheen=.8, sheen_rough=.35, sheen_tint=(1, .95, .9), normal=b)); return m


def materials():
    m = {}
    m['skin'] = M.clay('o_skin', scale=1.0, sss=.32, rough=.55, sss_s=.065, prints=.18, lumps=.14)
    t_ = m['skin'].node_tree; pb_ = next(n for n in t_.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled')        # far less light through his ears
    t_.links.new(M.mth(t_, 'SUBTRACT', .32, M.mth(t_, 'MULTIPLY', M.attr(t_, 'earmask', 'Fac'), .27)).outputs[0], pb_.inputs['Subsurface Weight'])
    m['belt'] = M.leather('o_belt', (.012, .011, .012), .30, 3.0, worn=(.05, .045, .045))
    m['steel'] = M.metal('o_steel', (.80, .81, .83), .17, .07)
    m['hskin'] = M.clay('o_hskin', scale=1.4, sss=.22, rough=.58, sss_s=.04, prints=.20, lumps=.24)
    m['nail'] = M.plain('o_nail', srgb('#e8b49c'), .45, sss=.3)
    m['eye'] = frank.eye_mat('o_eye', iris='#86592c', pupil=.926, iris_c=.805)
    m['lash'] = M.plain('o_lash', srgb('#3a261c'), .6)
    m['hairclay'] = M.clay('o_hairclay', scale=1.7, sss=.04, rough=.66, sss_s=.01, prints=.06, lumps=.10)
    m['hair'] = M.fibre('o_hair', .72, .40)
    m['brow'] = M.fibre('o_brow', .70, .45)
    m['teeth'] = M.plain('o_teeth', srgb('#f1ead9'), .25, coat=.5, sss=.2)
    m['tongue'] = M.clay('o_tongue', color=srgb('#b4454c'), use_col=False, scale=1.2, rough=.32, sss=.3)
    m['navy'] = M.cloth('o_navy', srgb(COLS['navy_d']), srgb(COLS['navy_l']), uvscale=200, kind='twill', flecks=0, sheen=.32, bumps=.16, rough=.86)
    m['capnavy'] = M.cloth('o_capnavy', srgb('#141b2f'), srgb('#29345a'), uvscale=130, kind='twill', flecks=0, sheen=.3, bumps=.25)
    m['band'] = M.felt('o_band', srgb('#0c0c0e'), scale=3, sheen=.45)
    m['peak'] = M.glossblack('o_peak', (.008, .008, .010), .10, coat=1.0)
    m['strap'] = M.leather('o_strap', (.012, .011, .012), .30, 3.0, worn=(.05, .045, .045))
    m['btn'] = M.metal('o_btn', (.60, .61, .63), .28, .12, dark=(.28, .28, .30))
    m['shirt'] = M.cloth('o_shirt', srgb(COLS['shirt']), srgb('#e4dfd3'), uvscale=230, kind='plain', flecks=0, sheen=.1, bumps=.15)
    m['tie'] = M.cloth('o_tie', srgb('#0c0c0f'), srgb('#1e1e25'), uvscale=170, kind='twill', flecks=0, sheen=.6, bumps=.2, rough=.6)
    m['boot'] = M.leather('o_boot', srgb('#0f0c0b'), .20, 2.0, worn=srgb('#3b2e28'))
    m['sole'] = M.plain('o_sole', srgb('#1a1310'), .7)
    m['lace'] = M.plain('o_lace', srgb('#141212'), .6, sheen=.3)
    m['sock'] = M.felt('o_sock', srgb(COLS['sock']), scale=3)
    m['fz'] = M.fibre('o_fz', .95, .7)
    m['nb'] = M.leather('o_nb', (.016, .015, .017), .36, 3.0, worn=(.07, .065, .07))
    m['page'] = M.plain('o_page', srgb('#efe7d0'), .80, bump_s=.2, scale=6)
    m['elastic'] = M.plain('o_elastic', srgb('#101013'), .5, sheen=.3)
    m['pencil'] = M.plain('o_pencil', srgb('#d8a530'), .35, coat=.4)
    m['jumper'] = knit_mat('o_jumper', JG)
    m['cord'] = cord_mat('o_cord', srgb(COLS['cord_d']), srgb(COLS['cord_l']))
    m['shoe'] = M.leather('o_shoe', srgb(COLS['shoe']), .30, 2.2, worn=srgb('#6a4026'))
    m['mask'] = knit_mat('o_mask', OH.BGAUGE)
    m['yarn'] = M.fibre('o_yarn', .85, .6)
    m['wstrap'] = M.leather('o_wstrap', srgb('#5a3420'), .42, 4.0, worn=srgb('#7c4c2e'))
    m['wcase'] = M.metal('o_wcase', (.78, .79, .81), .22, .08)
    m['wface'] = M.plain('o_wface', srgb('#f3ecd8'), .35, coat=.6)
    m['whand'] = M.plain('o_whand', srgb('#15130f'), .4)
    return m


# ------------------------------------------------------------------------------------------------ Blender: the head
def head(E, m, cap=True, mask=None, fur=1.0, detail=1.0, parent=None, cap_tip=0.0):
    """Head units; returns its root empty and the Head. Scale and place the root."""
    hd = OH.Head(E, capped=cap, mask=mask, cap_tip=cap_tip); root = parent or bl.empty('o_head'); d = 1 / detail

    def keep(o): o.parent = root; return o
    em = lambda P, N: (np.clip(1 - hd.ears(P) / .035, 0, 1) * np.clip((np.abs(P[:, 0]) - .46) / .06, 0, 1)).astype(np.float32)
    keep(bl.sculpt('o_head', hd.f, (-1.06, -1.14, -2.00), (1.06, 1.00, 1.24), .0110 * d, m['skin'], disp=frank.clay_disp(amp=.7), paint=hd.paint, attrs={'earmask': em}))
    for k, c in OH.EYE.items():
        th = np.linspace(.001, np.pi - .001, 48); o = bl.lathe('o_eye', [(OH.EYE_R * np.sin(a), OH.EYE_R * np.cos(a)) for a in th[::-1]], m['eye'], seg=64)
        o.location = [float(x) for x in c]; g = E['gaze']; o.rotation_euler = (-g[1], 0, g[0] + (.035 if k == 'r' else -.035)); keep(o)
    cover = hd.mask_cover if hd.mask is not None else None
    lashes(hd, E, m, keep)
    brows(hd, E, m, keep, fur, cover)
    hair(hd, m, keep, fur, d)
    mouth(hd, E, m, keep)
    if cap: put_cap(hd, m, keep, d)
    if hd.mask is not None: put_mask(hd, m, keep, d, fur)
    return root, hd


def lashes(hd, E, m, keep):
    """A fine dark line along each upper lid (a soft crescent when the eyes shut)."""
    for k, c in OH.EYE.items():
        s = -1 if k == 'r' else 1; n, lo = hd.lid_planes[k]
        e1 = np.array([1.0, 0, 0]) - n * n[0]; e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1); e2 = e2 if e2[1] < 0 else -e2
        ph = np.radians(np.linspace(14, 166, 26)); r_ = OH.EYE_R + .018
        pts = c[None] + r_ * (np.cos(ph)[:, None] * e1 + np.sin(ph)[:, None] * e2)
        tap = np.sin(np.linspace(0, np.pi, 26)) ** .6 * (1 + .5 * np.clip((pts[:, 0] - c[0]) * s / .12, 0, 1))
        keep(bl.tube_mesh('o_lash', pts, .0052 * (.25 + .75 * tap), m['lash'], seg=8))
        if E['low_' + k] > 1.1:                                         # eyes squeezed into crescents: a fine dark line on the lower lid too
            e1 = np.array([1.0, 0, 0]) - lo * lo[0]; e1 /= np.linalg.norm(e1); e2 = np.cross(lo, e1); e2 = e2 if e2[1] < 0 else -e2
            ph = np.radians(np.linspace(28, 152, 22)); pts = c[None] + (OH.EYE_R + .014) * (np.cos(ph)[:, None] * e1 + np.sin(ph)[:, None] * e2)
            keep(bl.tube_mesh('o_lash', pts, .0034 * (.3 + .7 * np.sin(np.linspace(0, np.pi, 22)) ** .6), m['lash'], seg=8))


def brows(hd, E, m, keep, fur, cover=None):
    for k in 'rl':
        sd = 3 if k == 'r' else 8
        path = hd.brow_path(k); nn = S.grad(hd.f, path.astype(np.float32), .01); path = OH.snap(hd.f, path) + nn * .014
        b, lock = W.along(path, hd.BROW_R, int(520 * fur), locks=10, seed=sd + 20, span=(.30, .55), start=(0, .72), tight=.5, wave=.14, freq=4, twist=.8, k=12)
        if cover is not None:                                          # the knit hides what's under it
            ok = (cover(b.reshape(-1, 3).astype(np.float32)).reshape(len(b), -1) > -.004).all(1); b, lock = b[ok], lock[ok]
        if len(b): keep(bl.strands('o_brow', b, .0062 * np.linspace(1, .25, 12), m['brow'], W.shade(len(b), srgb(COLS['brow_d']), srgb(COLS['brow_l']), sd, lock)))


def hair(hd, m, keep, fur, d=1.0):
    """The clay of his hair, combed, and soft strands lying on it the way it's combed."""
    ob, V, Q, N, cols = bl.sculpt('o_hairclay', hd.hair_f, (-.80, -.95, -.40), (.80, .92, 1.30), .0105 * d, m['hairclay'], paint=hd.hair_paint, keep=True,
                                  disp=lambda P, N: (.0055 * _comb(hd, P) + .004 * S.fbm(P * 6, 2, 41)).astype(np.float32))
    keep(ob)
    w = np.ones(len(V))
    if hd.capped:
        w = (((V - hd.cap_o) @ hd.cap_n) < -.025).astype(float) + 1e-4
    n = int((6500 if not hd.capped else 2800) * fur)
    roots, nr, _, _ = bl.scatter(V, Q, n, seed=11, weight=w)
    if hd.capped:
        ok = ((roots - hd.cap_o) @ hd.cap_n) < -.02; roots, nr = roots[ok], nr[ok]
    fl = hd.hair_flow(roots.astype(np.float32))
    p = W.on_surface(roots, nr, fl, .21 if not hd.capped else .15, seed=12, lift=.0, curl=0.0, spread=.04, k=9, jitter=.25)
    P = p.reshape(-1, 3).astype(np.float32); u = np.tile(np.linspace(0, 1, 9), len(p)).astype(np.float32)
    for _ in range(10):                                                # combed: they lie on the clay
        P = P - S.grad(hd.hair_f, P, .006) * (hd.hair_f(P) - (F(.004) + F(.006) * u))[:, None]
    p = P.reshape(p.shape)
    out = (hd.hair_region(P) > .012).reshape(len(p), -1)                 # stop each strand at the hairline (and under the cap's band)
    if hd.capped: out |= ((P - hd.cap_o) @ hd.cap_n > -.015).reshape(len(p), -1)
    k = p.shape[1]; cut = np.where(out.any(1), np.maximum(out.argmax(1) - 1, 0), k - 1)
    j = np.minimum(np.arange(k)[None, :], cut[:, None]); p = p[np.arange(len(p))[:, None], j]; p = p[cut >= 3]
    lock = np.random.default_rng(13).integers(0, 40, len(p))
    keep(bl.strands('o_hair', p, .0050 * np.linspace(1, .35, 9), m['hair'], W.shade(len(p), srgb('#6a4630' if hd.capped else COLS['hair_d']), srgb(COLS['hair_l']), 14, lock, .45)))


def _comb(hd, P):
    """The comb's grooves: they run along the flow, so they change across it."""
    fl = hd.hair_flow(P)
    side = np.cross(fl, P - hd.HC); side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-6)
    return np.sin((side * P).sum(1) * 90 + 2 * S.fbm(P * 3, 2, 43))


def mouth(hd, E, m, keep):
    w, mz, lowz, sk, my, upz = hd.mouth; oc = E['open']
    if oc > .12 and E.get('tongue', 0) or oc > .3:
        keep(bl.sculpt('o_tongue', S.ellip((sk, my + .16, lowz + .06), (w * .50, .12, .045 + .02 * oc)), (-.6, -1, -1.3), (.6, 0, 0), .016, m['tongue']))
    if oc > .03 and (E.get('teeth', 0) or oc > .3):
        top = S.inter(S.box((sk, my + .10, upz - .030), (w * .74, .085, .040), .022), S.ellip((sk, my + .19, upz - .02), (w * .82, .20, .30)))
        for j in range(-3, 4):
            top = S.sub(top, S.box((sk + j * w * .21, my + .05, upz - .06), (.0035, .09, .035)), k=.006)
        keep(bl.sculpt('o_teeth', top, (-.6, -1.1, -1.2), (.6, .1, .1), .010, m['teeth']))


def put_cap(hd, m, keep, d=1.0):
    lo, hi = (-.95, -1.30, .30), (.95, 1.05, 1.45)
    uv = lambda P, N: np.stack([np.arctan2(P[:, 0], -(P[:, 1] - .08)) * .75, (P - hd.cap_o) @ hd.cap_n], 1)
    keep(bl.sculpt('o_capband', hd.cap_band, lo, hi, .0090 * d, m['band'], disp=lambda P, N: (.0025 * S.fbm(P * 9, 2, 3)).astype(np.float32)))
    keep(bl.sculpt('o_capcrown', hd.cap_crown, lo, hi, .0090 * d, m['capnavy'], uv=uv,
                   disp=lambda P, N: (.004 * S.fbm(P * 4, 2, 5) + .010 * np.exp(-(((P - hd.cap_o) @ hd.cap_n - .30) / .05) ** 2) * (np.sin(np.arctan2(P[:, 0], -(P[:, 1] - .08)) * 9) ** 2)).astype(np.float32)))
    keep(bl.sculpt('o_cappeak', hd.cap_peak, (-.80, -1.40, .10), (.80, -.10, .95), .0070 * d, m['peak']))
    keep(bl.tube_mesh('o_capstrap', hd.strap, .016, m['strap'], seg=10, squash=.45))
    for p in hd.strap_btn:
        nn = S.grad(hd.cap_band, p[None].astype(np.float32), .01)[0]
        o = bl.lathe('o_capbtn', [(.001, .016), (.020, .014), (.030, .008), (.032, .0), (.001, .0)][::-1], m['btn'], seg=24)
        o.rotation_euler = Matrix(S.frame(nn).tolist()).to_euler(); o.location = [float(x) for x in p + nn * .004]; keep(o)


def put_mask(hd, m, keep, d=1.0, fur=1.0):
    lo, hi = hd.mask_box
    ob, V, Q, N, cols = bl.sculpt('o_mask', hd.mask, lo, hi, .0070 * d, m['mask'], disp=hd.knit_disp, paint=hd.mask_paint, uv=lambda P, N: hd.knit_uv(P), keep=True)
    keep(ob)
    out = np.clip((N * S.grad(hd.mask_under, V.astype(np.float32), .01)).sum(1) * 2, 0, 1)
    keep(bl.fuzz('o_maskfz', V, Q, int(9000 * fur), .026, .0009, m['fz'], cols, seed=17, lift=.45, curl=1.1, k=6, weight=out + .001, col_jitter=.08))
    blue, cream = srgb(OH.MASK_COL), srgb(OH.TIE2_COL)
    for j, path in enumerate(hd.ties):                                   # two ties that don't match: the blue ran out
        c0 = blue if j == 0 else cream
        p, lock = W.along(path, (.020, .022, .022, .022, .021, .020), 150, locks=2, seed=40 + j, span=(.97, 1.0), start=(0, .02), tight=.10, wave=.0, twist=22.0, k=40)
        keep(bl.strands('o_tie', p, .0055 * np.ones(40), m['yarn'], W.shade(len(p), tuple(np.array(c0) * .7), c0, 41 + j, lock, .3)))
    for j, path in enumerate(hd.tails):
        c0 = blue if j == 0 else cream
        p, lock = W.along(path, (.020, .020, .019, .016, .010), 120, locks=2, seed=50 + j, span=(.96, 1.0), start=(0, .03), tight=.10, wave=.0, twist=18.0, k=36)
        keep(bl.strands('o_tail', p, .0052 * np.concatenate([np.ones(30), np.linspace(1, .5, 6)]), m['yarn'], W.shade(len(p), tuple(np.array(c0) * .7), c0, 51 + j, lock, .3)))
    for j, r in enumerate(hd.rungs):                                    # the dropped stitch's ladder: loose strands of yarn across the run
        p, lock = W.along(S.catmull(r, 4), (.009, .010, .009), 40, locks=1, seed=80 + j, span=(.97, 1.0), start=(0, .02), tight=.10, wave=.0, twist=16.0, k=14)
        keep(bl.strands('o_rung', p, .0040 * np.ones(14), m['yarn'], W.shade(len(p), tuple(np.array(blue) * .7), blue, 81 + j, lock, .3)))
    if hd.knot is not None:                                             # the knot, tied twice and much too big: two lumps of both yarns
        kn = hd.knot
        for jj, (off, sc) in enumerate(((np.zeros(3), 1.0), (np.array([.050, .060, -.105]), .88))):
            for j, (ax, r0) in enumerate((((1, .3, .2), .098), ((.2, 1, .5), .090), ((.5, -.3, 1), .084), ((-.6, .4, .7), .076), ((.3, .8, -.5), .070))):
                ax = np.array(ax, float); ax /= np.linalg.norm(ax); e1 = np.cross(ax, (0, 0, 1.0)); e1 = e1 if np.linalg.norm(e1) > .1 else np.cross(ax, (1, 0, 0)); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1)
                t = np.linspace(0, 2 * np.pi, 34); path = kn + off + sc * r0 * (np.cos(t)[:, None] * e1 + np.sin(t)[:, None] * e2) + ax * .012 * np.sin(2 * t)[:, None]
                p, lock = W.along(path, (.025, .027, .025), 150, locks=2, seed=60 + j + 7 * jj, span=(.97, 1.0), start=(0, .02), tight=.1, wave=0, twist=20, k=34)
                c0 = blue if (j + jj) % 2 == 0 else cream
                keep(bl.strands('o_knot', p, .0055 * np.ones(34), m['yarn'], W.shade(len(p), tuple(np.array(c0) * .7), c0, 61 + j + 7 * jj, lock, .3)))


# ------------------------------------------------------------------------------------------------ Blender: the body
def button(keep, m, p, n, r=.034, name='o_btn'):
    """A plain domed button: no crest, no number."""
    o = bl.lathe(name, [(.001, .020 * r / .034), (r * .55, .018 * r / .034), (r * .85, .011 * r / .034), (r, .003), (r * .96, -.004), (.001, -.004)][::-1], m['btn'], seg=36)
    o.rotation_euler = Matrix(S.frame(n).tolist()).to_euler(); o.location = [float(x) for x in p + n * .004]; keep(o)


def put_hand(keep, m, wrist, Y, face, kind, left, hs=.29, d=1.0, name='o_hand', fore=None, glove=False):
    """A hand at the wrist: fingers along Y, the palm facing 'face'. fore = (the arm's end, its direction): a bent wrist joins them.
    Returns its matrix."""
    hd = H.Hand(hand_pose(kind), HandStyle(nails=True, lines=True, creases=True, knuckle=1.15, plump=.95, flesh=.70, wrist=(.232, .212, -.42, .78)))
    Y = np.asarray(Y, float); Y /= np.linalg.norm(Y); fc = np.asarray(face, float); fc = fc - (fc @ Y) * Y; fc /= np.linalg.norm(fc)
    X = np.cross(Y, -fc); R = np.stack([X, Y, -fc], 1)
    Mx = Matrix(R.tolist()).to_4x4()
    if left: Mx = Mx @ Matrix.Diagonal((-1, 1, 1, 1))
    Mx = Matrix.Translation([float(a) for a in wrist]) @ Mx @ Matrix.Scale(hs, 4) @ Matrix.Translation((0, .56, 0))
    hf = hd.f
    if fore is not None:                                                # a bony wrist, bending from the forearm into the hand
        wr, frm = np.asarray(fore[0], float), np.asarray(fore[1], float); iv = np.array(Mx.inverted()); wk = hs / .47
        wp = [wrist + Y * .150 * wk, wrist + Y * .055 * wk - frm * .006, wr + Y * .004 - frm * .030, wr - frm * .14]
        lp = S.catmull([tuple((iv @ np.append(q, 1.0))[:3]) for q in wp], 6)
        hf = S.union(hd.f, S.tube(lp, np.interp(np.linspace(0, 1, len(lp)), [0, .5, 1], [.240, .222, .200])), k=.12)
    if glove:                                                           # a black leather glove: the same hand, a touch fuller, no nails
        gm = m.get('glove') or M.leather('o_glove', srgb('#121214'), .38, 5.0, worn=srgb('#2a2a2e')); m['glove'] = gm
        o = bl.sculpt(name, lambda P: hf(P) - np.float32(.025), (-1.35, -1.60, -1.10), (1.15, 1.90, .75), .016 * d, gm); o.matrix_world = Mx; keep(o)
        return Mx
    o = bl.sculpt(name, hf, (-1.35, -1.60, -1.10), (1.15, 1.90, .75), .016 * d, m['hskin'], disp=hand_disp, paint=skin_paint(hd)); o.matrix_world = Mx; keep(o)
    for nf, zc in zip(hd.nails, hd.nail_c):
        q = bl.sculpt('o_nail', nf, np.array(zc) - .16, np.array(zc) + .16, .010, m['nail']); q.matrix_world = Mx; keep(q)
    return Mx


def sleeve(keep, m, pts, side, mat, d, uvr, name, knit=False, cuff_mat=None):
    """A sleeve along the arm (shoulder to wrist), with its folds; returns the limb."""
    rad = [.128, .124, .110, .098, .090] if not knit else [.146, .142, .128, .116, .108]
    a_, e_, b_ = np.array(pts[1]), np.array(pts[2]), np.array(pts[3])
    lp = pts[:2] + [tuple(a_ + (e_ - a_) * .72), tuple(e_), tuple(e_ + (b_ - e_) * .26)] + pts[3:]; lr = rad[:2] + [rad[2] * .98, rad[2] * 1.02, rad[2] * .96] + rad[3:]
    L = G.Limb([tuple(p) for p in lp], lr, smooth=5, k=.025)
    s_el = np.linalg.norm(np.array(pts[1]) - pts[0]) + np.linalg.norm(np.array(pts[2]) - pts[1])
    inner = np.array([-side * .55, .75, -.10]); ef = G.elbow_folds(L, s_el, inner, amp=.026 if not knit else .018, width=.22, n=5, seed=2 if side > 0 else 5)
    sof = G.soft_folds(L, .008 if not knit else .006, seed=11 if side > 0 else 13)
    T = np.array(pts[-1]) - np.array(pts[-2]); T /= np.linalg.norm(T); e = np.array(pts[-1]) - T * (.075 if not knit else .02)    # a little too short
    bore = S.cone(tuple(e - T * .03), tuple(e + T * .2), rad[-1] * .90, rad[-1] * .92); near = S.sphere(tuple(e), .36)

    def fcut(Pp):
        plane = np.where(near(Pp) < 0, (Pp - e) @ T, np.float32(-1.0))
        return S.smax(S.smax(L.f(Pp), plane.astype(np.float32), .018), -bore(Pp), .010)

    def fold(Pp, N):
        o = ef(Pp, N) + sof(Pp, N)
        if knit:
            s, a, r = L.param(Pp); uv = np.stack([a * float(L.R.mean()), s], 1)
            h, row, col = OH.knit_cells(uv, JG)
            cuffz = np.clip((s - (L.L[-1] - .15)) / .02, 0, 1)
            rib = .010 * np.sin(a * float(L.R.mean()) / JG * np.pi * 1.0) ** 2
            o = o + (.010 * (h - .38)) * (1 - cuffz) + (rib - .006) * cuffz
        return o
    lo_ = (L.P - L.R[:, None]).min(0) - .08; hi_ = (L.P + L.R[:, None]).max(0) + .08
    pp = (lambda P, N: _knit_paint(P, L.uv(P), JG)) if knit else None
    keep(bl.sculpt(name, fcut, tuple(lo_), tuple(hi_), .0105 * d, mat, disp=fold, uv=L.uv, paint=pp))
    return L


def _knit_paint(P, uv, g):
    h, row, col = OH.knit_cells(uv, g)
    c = np.tile(np.array(srgb(COLS['jumper'])), (len(P), 1))
    rng = np.random.default_rng(9); jit = rng.normal(size=4096) * .045
    c = c * (1 + jit[(row * 131 + col * 31) % 4096][:, None])
    fl = (rng.random(4096) < .07)[(row * 57 + col * 13) % 4096]                                   # a heathered oatmeal yarn: darker and lighter flecks
    c[fl] = c[fl] * .50 + np.array(srgb(COLS['jumper2'])) * .50
    fl2 = (rng.random(4096) < .06)[(row * 29 + col * 71) % 4096]; c[fl2] = c[fl2] * .55 + np.array(srgb(COLS['jumper3'])) * .45
    c = c * (.80 + .22 * h[:, None]) * (1 + .05 * S.fbm(P * 3, 2, 7)[:, None])
    return np.clip(c, 0, 1)


def legs(keep, m, d, outfit):
    mat = m['navy'] if outfit == 'duty' else m['cord']
    hem = .40 if outfit == 'duty' else .27                               # a little too short, on duty
    for sx in (-1, 1):
        pts = [(sx * .175, .062, 1.68), (sx * .192, .050, 1.20), (sx * .196, .030, .80), (sx * .200, .040, .45), (sx * .202, .045, hem)]
        L = G.Limb(pts, [.150, .128, .110, .105, .105], smooth=8, k=.03)
        ef = G.elbow_folds(L, 1.18, np.array([0, 1, 0]), amp=.014, width=.20, n=4, seed=3 + sx); br = G.elbow_folds(L, L.L[-1] - .10, np.array([0, -1.0, 0]), amp=.020, width=.12, n=4, seed=8 + sx)
        sof = G.soft_folds(L, .008, seed=21 + sx)

        def lf(Pp, N, ef=ef, br=br, sof=sof):
            crease = .010 * np.exp(-(((Pp[:, 0] - sx * .200)) / .030) ** 2) * (Pp[:, 1] < 0) if outfit == 'duty' else 0
            return ef(Pp, N) + br(Pp, N) + sof(Pp, N) + crease
        keep(bl.sculpt('o_leg', lambda Pp, L=L: S.smax(L.f(Pp), np.float32(hem) - Pp[:, 2], .015), (-.55, -.40, hem - .05), (.55, .45, 1.95), .0115 * d, mat, disp=lf, uv=L.uv))
        # a sock between the hem and the boot: he's grown since they gave him these trousers
        keep(bl.lathe('o_sock', [(.001, .17), (.092, .17), (.094, .22), (.090, hem + .02), (.001, hem + .02)], m['sock'], seg=40, loc=(sx * .202, .045, 0)))
        boot(keep, m, d, sx, outfit)
    # the seat of the trousers (under the jacket, but the mirror sees under the jacket's hem)
    keep(bl.sculpt('o_seat', S.inter(S.ellip((0, .085, 1.62), (.325, .170, .225)), S.halfspace((0, 0, 1), 1.75)), (-.5, -.4, 1.30), (.5, .45, 1.80), .0125 * d, mat,
                   uv=cyl_uv(.5)))


def boot(keep, m, d, sx, outfit):
    toe = 7 * sx; base = (sx * .202, .040, 0); R = S.euler(0, 0, toe)
    duty = outfit == 'duty'
    f0 = S.union(S.ellip((0, -.21, .092), (.132, .300, .098)), S.ellip((0, .03, .110), (.118, .165, .118)), S.ellip((0, -.37, .090), (.124, .150, .090)), k=.07)
    if duty: f0 = S.union(f0, S.cone((0, .015, .10), (0, .010, .245), .118, .103), k=.06)                    # boots: up over the ankle
    f0 = S.inter(f0, S.halfspace((0, 0, -1), -.032), k=.01)
    up_ = S.sub(f0, S.tube([(-.11, -.235, .14), (0, -.255, .180), (.11, -.235, .14)], .004), k=.014)
    keep(bl.sculpt('o_boot', S.move(up_, base, R), (-.75, -.85, -.02), (.75, .45, .40), .0090 * d, m['boot' if duty else 'shoe']))
    sole = S.inter(S.grow(f0, .013), S.box((0, -.13, .023), (.22, .45, .023), .008)); heel = S.box((0, .095, .032), (.098, .078, .032), .012)
    keep(bl.sculpt('o_sole', S.move(S.union(sole, heel), base, R), (-.75, -.85, -.02), (.75, .45, .2), .010 * d, m['sole']))
    Rm = np.asarray(R, float)
    for q in range(4):                                                  # the laces
        y = -.165 + .042 * q; z = .192 - .028 * q
        a = Rm @ np.array([-.050, y, z]) + base; b = Rm @ np.array([.050, y + .008, z - .004]) + base
        keep(bl.tube_mesh('o_lace', [a, (a + b) / 2 + np.array([0, -.004, .010]), b], .0075, m['lace'], seg=8))


def uniform(keep, m, d, info, shrug=0.0, hunch=0.0):
    b = figure(shrug, hunch); jo = jacket_form(b); jf = jacket_f(jo)
    but = v3(0, -.30, 1.90)

    def jfold(P, N):
        dx = P - but; r = np.sqrt(dx[:, 0] ** 2 + dx[:, 2] ** 2); a = np.arctan2(dx[:, 2], np.abs(dx[:, 0]))
        front = np.clip(-P[:, 1] / .22, 0, 1)
        o = .010 * front * np.exp(-((r - .20) / .18) ** 2) * np.sin(a * 7 + 1.2 * np.sin(r * 8)) * (P[:, 2] < 2.4)
        back = np.clip(P[:, 1] / .22, 0, 1); w = np.exp(-((P[:, 2] - 1.95) / .14) ** 2)
        o = o + .014 * back * w * np.sin(P[:, 2] * 40 + 3.0 * S.vnoise(P * 2.2, 5)) * (.6 + .4 * S.vnoise(P * 3, 6))
        sk = np.clip((1.80 - P[:, 2]) / .3, 0, 1); an = np.arctan2(P[:, 0], -P[:, 1])
        return o + .012 * sk * np.sin(an * 7 + 1.5 * np.sin(an * 3 + 1)) + S.fbm(P * 3.0, 3, 12) * .008
    J = bl.sculpt('o_jacket', jf, (-.70, -.60, 1.38), (.70, .60, 2.95), .0115 * d, m['navy'], disp=jfold, uv=cyl_uv(.5), keep=True); keep(J[0]); info['jacket'] = J

    def panel(name, poly, mat, offset=.004, thick=.026, swell=.0, h=.010, fn=jo, start=-1.2, rotuv=0.0, dirn=(0, 1, 0)):
        V, Q, xz, drop = G.conform(fn, poly, dirn=dirn, start=start, offset=offset, thick=thick, h=h * d, swell=swell)
        c, s = np.cos(rotuv), np.sin(rotuv); uv = np.stack([xz[:, 0] * c - xz[:, 1] * s, xz[:, 0] * s + xz[:, 1] * c], 1)
        keep(bl.make_mesh(name, V, Q, mat, uv=uv)); return drop
    for s in (-1, 1):                                                   # lapels
        lap = np.array(LAPEL) * [s, 1]
        panel('o_lapel', lap, m['navy'], offset=.010, thick=.026, swell=.020, rotuv=s * .9)
    for s in (-1, 1):                                                   # breast pockets: a flap and a plain button each; hip pockets: a flap
        fl = np.array([(.135, 2.335), (.330, 2.330), (.335, 2.250), (.240, 2.225), (.140, 2.255)]) * [s, 1]
        drop = panel('o_flap', fl, m['navy'], offset=.012, thick=.022, rotuv=.1 * s)
        p, n = drop([(s * .236, 2.262)]); button(keep, m, p[0] + n[0] * .018, n[0], .024)
        fl = np.array([(.150, 1.745), (.348, 1.730), (.352, 1.665), (.150, 1.675)]) * [s, 1]
        panel('o_flap', fl, m['navy'], offset=.012, thick=.022, rotuv=.1 * s)
    dropj = G.conform(jo, [(-.05, 1.4), (.05, 1.4), (.05, 2.2), (-.05, 2.2)], start=-1.2, h=.04)[3]
    for z in (2.080, 1.905, 1.730, 1.575):                              # four plain buttons down the front
        p, n = dropj([(.022, z)]); button(keep, m, p[0] + n[0] * .010, n[0], .036)
    # a whistle chain from the top button into his right breast pocket: the one thing on him that says police, and it isn't a badge
    ch = []
    for t in np.linspace(0, 1, 50):
        x = -.030 - .196 * t; z = 2.080 + .152 * t - .085 * np.sin(np.pi * t); q, nq = dropj([(x, z)]); ch.append(q[0] + nq[0] * (.024 + .010 * np.sin(np.pi * t)))
    ch = np.array(ch); Lc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ch, axis=0), axis=1))]); nl = int(Lc[-1] / .020)
    for i in range(nl):
        s0 = (i + .5) / nl * Lc[-1]; c = np.array([np.interp(s0, Lc, ch[:, k]) for k in range(3)]); t2 = np.array([np.interp(min(s0 + .01, Lc[-1]), Lc, ch[:, k]) for k in range(3)]) - c
        T = t2 / max(np.linalg.norm(t2), 1e-9); up = np.array([0, -1.0, 0]) if i % 2 else np.cross(T, (0, -1.0, 0)); up = up - (up @ T) * T; up /= np.linalg.norm(up)
        ring = [c + T * .0140 * np.cos(a) + up * .0085 * np.sin(a) for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)]
        keep(bl.tube_mesh('o_chain', ring, .0034, m['btn'], seg=6, closed=True))
    whistle(keep, m, dropj)
    belt_and_cuffs(keep, m, d, jo, dropj)
    shoulder_radio(keep, m, jo, dropj)
    for s in (-1, 1):                                                   # epaulettes: plain straps, a plain button
        c = np.array([s * .305, .045 - .045 * hunch, 2.700 + .045 * shrug]); ax = np.array([s * 1.0, .0, -.42 + .20 * shrug]); ax /= np.linalg.norm(ax)
        Rr = S.frame(ax, (0, 1, 0))
        epf = lambda P, c=c, Rr=Rr: S.smax(S.shell(S.grow(jo, .036), .026)(P), S.box((0, 0, 0), (.058, .075, .150), .025)(((P - c) @ Rr).astype(np.float32)), .01)
        keep(bl.sculpt('o_epaulette', epf, tuple(c - .3), tuple(c + .3), .0080 * d, m['navy'], uv=cyl_uv(.5)))
        q = c + Rr @ np.array([0, 0, -.105]); nn = S.grad(jo, (q + np.array([0, 0, .2]))[None].astype(np.float32), .01)[0]
        qq = q.copy()
        for _ in range(30): qq = qq + nn * (-float(jo(qq[None].astype(np.float32))[0]) + .036) * .8                # resting on the strap
        button(keep, m, qq, nn, .022)
    col = S.catmull([(-.252, -.040, 2.775), (-.208, .165, 2.870), (0, .238, 2.905), (.208, .165, 2.870), (.252, -.040, 2.775)], 6)
    cL = G.Limb(col, [.040] * len(col), smooth=0)
    keep(bl.sculpt('o_collar', S.scale3(S.tube(col, .042), (1, 1, 1.25)), (-.40, -.30, 2.55), (.40, .40, 3.10), .0085 * d, m['navy'], uv=cL.uv))
    # the shirt, its collar, the tie
    sf = lambda P: S.smax(S.smax(S.grow(b, .012)(P), P[:, 1] - np.float32(.05), .02), np.abs(P[:, 0]) - np.float32(.24), .02)
    keep(bl.sculpt('o_shirt', sf, (-.35, -.45, 2.0), (.35, .2, 2.90), .012 * d, m['shirt'], uv=cyl_uv(.5)))
    keep(bl.lathe('o_shirtband', [(.180, 2.60), (.186, 2.70), (.184, 2.80), (.178, 2.815)], m['shirt'], seg=72, loc=(0, .035, 0)))
    nc = S.cone((0, .035, 2.58), (0, .035, 2.90), .196, .186)
    for s in (-1, 1):
        tri = [(s * .020, 2.795), (s * .150, 2.770), (s * .118, 2.640), (s * .052, 2.665)]
        V, Q, xz, _ = G.conform(nc, tri, start=-1.2, offset=.006, thick=.018, h=.007 * d)
        keep(bl.make_mesh('o_shirtwing', V, Q, m['shirt'], uv=xz))
    knot = S.box((0, -.175, 2.705), (.040, .030, .046), .028)
    keep(bl.sculpt('o_tieknot', knot, (-.15, -.32, 2.58), (.15, -.05, 2.82), .0060 * d, m['tie'], uv=lambda P, N: P[:, [0, 2]]))
    blade = [(-.034, 2.668), (.034, 2.668), (.052, 2.40), (.060, 2.20), (0, 2.13), (-.060, 2.20), (-.052, 2.40)]
    V, Q, xz, _ = G.conform(S.grow(b, .012), blade, start=-1.2, offset=.010, thick=.016, h=.008 * d)
    keep(bl.make_mesh('o_tie', V, Q, m['tie'], uv=xz))
    # stray fibres on the serge
    ob, V_, Q_, N_, c_ = J
    Vd = np.empty(len(ob.data.vertices) * 3, np.float32); ob.data.vertices.foreach_get('co', Vd)
    keep(bl.fuzz('o_fzj', Vd.reshape(-1, 3), Q_, 9000, .022, .0008, m['fz'], np.tile(np.array(srgb('#2a3352')), (len(V_), 1)), seed=31, lift=.5, curl=.9, col_jitter=.10))


def jumper(keep, m, d, info):
    b = figure()
    jo = S.union(S.grow(b, .072), S.move(S.scale3(S.cone((0, 0, 1.40), (0, 0, 1.95), .400, .390), (1.0, .72, 1)), (0, .065, 0)), k=.10)
    nh = S.cone((0, .045, 2.66), (0, .05, 3.2), .200, .210)
    jf = lambda P: S.smax(S.smax(S.smax(jo(P), (np.float32(1.46) - P[:, 2]), .02), -nh(P), .02), P[:, 2] - np.float32(2.80) - np.float32(.06) * np.clip(P[:, 1] / .25, 0, 1), .02)
    uvf = cyl_uv(.47)

    def disp(P, N):
        uv = uvf(P, N); h, row, col = OH.knit_cells(uv, JG)
        z = P[:, 2]; rib = np.clip((1.60 - z) / .02, 0, 1)
        o = .012 * (h - .38) * (1 - rib) + (.011 * np.sin(uv[:, 0] / JG * np.pi) ** 2 - .006) * rib
        o = o + .008 * S.fbm(P * 2.5, 2, 7) + .006 * np.sin(z * 18 + 2 * np.sin(np.arctan2(P[:, 0], -P[:, 1]) * 2)) * np.clip((2.10 - z) / .4, 0, 1)
        return o.astype(np.float32)
    J = bl.sculpt('o_jumper', jf, (-.70, -.60, 1.40), (.70, .60, 2.95), .0085 * d, m['jumper'], disp=disp, paint=lambda P, N: _knit_paint(P, uvf(P, N), JG), uv=uvf, keep=True)
    keep(J[0]); info['jacket'] = J
    # the crew neck: a ribbed roll
    th = np.linspace(0, 2 * np.pi, 160)
    ring = np.stack([.218 * np.sin(th), .045 - .225 * np.cos(th), 2.770 - .072 * np.cos(th)], 1)
    rf = S.tube(ring[::4], .050)
    keep(bl.sculpt('o_crew', rf, (-.40, -.35, 2.60), (.40, .40, 2.95), .0070 * d, m['jumper'], uv=lambda P, N: np.stack([np.arctan2(P[:, 0], -(P[:, 1] - .045)) * .22, P[:, 2]], 1),
                   disp=lambda P, N: (.007 * np.sin(np.arctan2(P[:, 0], -(P[:, 1] - .045)) * 38) ** 2).astype(np.float32),
                   paint=lambda P, N: _knit_paint(P, np.stack([np.arctan2(P[:, 0], -(P[:, 1] - .045)) * .22, P[:, 2] * 3], 1), JG)))
    ob, V_, Q_, N_, c_ = J
    Vd = np.empty(len(ob.data.vertices) * 3, np.float32); ob.data.vertices.foreach_get('co', Vd)
    keep(bl.fuzz('o_fzk', Vd.reshape(-1, 3), Q_, 7000, .016, .0008, m['fz'], c_, seed=33, lift=.35, curl=1.1, col_jitter=.08))


def whistle(keep, m, dropj):
    """A plain nickel whistle hanging on the end of the chain, below his right breast pocket's flap. Big enough to read."""
    p, n = dropj([(-.236, 2.165)]); p, n = p[0], n[0]
    ax = np.array([1.0, 0, -.45]); ax = ax - (ax @ n) * n; ax /= np.linalg.norm(ax); up = np.cross(n, ax); up = up if up[2] > 0 else -up
    c = p + n * .050; wm = M.metal('o_whistle', (.90, .90, .92), .30, .08)
    keep(bl.lathe('o_whistle', [(.001, -.046), (.021, -.046), (.031, -.040), (.034, -.026), (.034, .026), (.031, .040), (.021, .046), (.001, .046)], wm, seg=28, loc=tuple(c), R=S.frame(ax)))
    keep(bl.tube_mesh('o_whistle', [c + ax * .030 + up * .007, c + ax * .100 + up * .007], .016, wm, seg=12, squash=.45))
    ring = [c - ax * .020 + up * .050 + .013 * (np.cos(a) * ax + np.sin(a) * up) for a in np.linspace(0, 2 * np.pi, 14, endpoint=False)]
    keep(bl.tube_mesh('o_whistle', ring, .0034, wm, seg=6, closed=True))
    keep(bl.tube_mesh('o_chain', [c - ax * .020 + up * .063, c - ax * .016 + up * .088], .0032, m['btn'], seg=6))


def belt_and_cuffs(keep, m, d, jo, dropj):
    """A plain black belt with a plain buckle, and a pair of plain steel handcuffs hooked on it at his right hip."""
    belt = lambda P: S.smax(S.shell(S.grow(jo, .026), .030)(P), (np.abs(P[:, 2] - np.float32(1.815)) - np.float32(.036)).astype(np.float32), .006)
    keep(bl.sculpt('o_belt', belt, (-.62, -.52, 1.74), (.62, .52, 1.89), .0070 * d, m['belt'], disp=lambda P, N: (.0015 * S.fbm(P * 12, 2, 5)).astype(np.float32)))
    p, n = dropj([(0.0, 1.815)])
    o = bl.extrude_poly('o_buckle', [(-.046, -.040), (.046, -.040), (.046, .040), (-.046, .040)], .012, m['steel'], .003, 2, holes=([(-.030, -.025), (-.030, .025), (.030, .025), (.030, -.025)],))
    o.location = tuple(p[0] + n[0] * .034); keep(o)
    keep(bl.tube_mesh('o_buckle', [p[0] + n[0] * .040 + np.array([-.022, 0, 0]), p[0] + n[0] * .040 + np.array([.004, 0, 0])], .0055, m['steel'], seg=8))
    for j, (zc, r) in enumerate(((1.790, .052), (1.648, .050))):               # two rings and their chain: the top one through the belt
        q, nq = dropj([(-.300 - .010 * j, zc)]); q, nq = q[0], nq[0]
        ax = np.array([1.0, 0, 0]); ax = ax - (ax @ nq) * nq; ax /= np.linalg.norm(ax); up = np.cross(nq, ax); up = up if up[2] > 0 else -up
        c = q + nq * (.044 if j == 0 else .050)
        ring = [c + r * (np.cos(a) * ax + np.sin(a) * up) for a in np.linspace(0, 2 * np.pi, 40, endpoint=False)]
        keep(bl.tube_mesh('o_cuff_ring', ring, .0095, m['steel'], seg=10, closed=True, squash=.7))
        hb = c + ax * (r + .004) - up * .010                                    # the lock: a plain block, no markings
        keep(bl.tube_mesh('o_cuff_lock', [hb - up * .016, hb + up * .016], .014, m['steel'], seg=10, squash=.55))
        if j == 0: top = c - up * r
        else: bot = c + up * r
    for i, t in enumerate(np.linspace(.18, .82, 3)):                             # the links between them
        cc = top + (bot - top) * t; T = (bot - top) / np.linalg.norm(bot - top); w = np.cross(T, nq) if i % 2 else nq
        lk = [cc + T * .013 * np.cos(a) + w * .008 * np.sin(a) for a in np.linspace(0, 2 * np.pi, 14, endpoint=False)]
        keep(bl.tube_mesh('o_cuff_link', lk, .0032, m['steel'], seg=6, closed=True))


def shoulder_radio(keep, m, jo, dropj):
    """A plain black radio handset clipped high on his left lapel, a coiled cord down to a plain black pouch on his belt.
    No markings, no brand."""
    plastic = M.plain('o_radio', srgb('#16161a'), .42, coat=.25, coat_rough=.3)
    grille = M.plain('o_grille', srgb('#2b2b31'), .65, bump_s=.6, scale=14)
    cordm = M.plain('o_cord', srgb('#0d0d10'), .35, coat=.3, coat_rough=.25)
    p, n = dropj([(.236, 2.505)]); p, n = p[0], n[0]
    up = np.array([0, 0, 1.0]); up = up - (up @ n) * n; up /= np.linalg.norm(up); up = np.asarray(S.rot(n, -8) @ up, float)     # clipped on a touch crooked
    sd = np.cross(up, n); c = p + n * (.058 + .024)                                                    # on the lapel, which stands off the cloth
    Rr = np.stack([sd, -n, up], 1)                                                                     # box: x across, y thickness (toward us is -y), z up
    o = bl.bevel_box('o_radio', (.088, .046, .150), plastic, .016, 3); o.matrix_world = Matrix.Translation(c.tolist()) @ Matrix(Rr.tolist()).to_4x4(); keep(o)
    g = bl.bevel_box('o_radio', (.064, .010, .070), grille, .006, 2); g.matrix_world = Matrix.Translation((c + n * .022 + up * .026).tolist()) @ Matrix(Rr.tolist()).to_4x4(); keep(g)
    b2 = bl.bevel_box('o_radio', (.012, .022, .036), plastic, .004, 2); b2.matrix_world = Matrix.Translation((c + sd * .048 + up * .012).tolist()) @ Matrix(Rr.tolist()).to_4x4(); keep(b2)
    keep(bl.tube_mesh('o_radio', [c + up * .075, c + up * .098 + sd * .004], .0075, plastic, seg=10))   # a stub aerial
    # the pouch on his belt, left hip
    q, nq = dropj([(.335, 1.805)]); q, nq = q[0], nq[0]
    upq = np.array([0, 0, 1.0]) - (np.array([0, 0, 1.0]) @ nq) * nq; upq /= np.linalg.norm(upq); sq = np.cross(upq, nq)
    cq = q + nq * (.052 + .028); Rq = np.stack([sq, -nq, upq], 1)
    o = bl.bevel_box('o_radio', (.095, .052, .140), plastic, .014, 3); o.matrix_world = Matrix.Translation(cq.tolist()) @ Matrix(Rq.tolist()).to_4x4(); keep(o)
    # the coiled cord: a helix round a path that lies on his chest (standing off the lapel, the pocket flap and the notebook side)
    lap = np.array(LAPEL, float); flap = np.array([(.135, 2.335), (.330, 2.330), (.335, 2.250), (.240, 2.225), (.140, 2.255)], float)
    way = [(.228, 2.425), (.262, 2.330), (.300, 2.215), (.330, 2.090), (.345, 1.990), (.342, 1.905)]
    C = S.catmull(way, 10); P_, N_ = dropj(C)
    off = .040 + .050 * (G.polydist(C, lap) < .01) + .042 * (G.polydist(C, flap) < .01)
    P_ = P_ + N_ * off[:, None]
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P_, axis=0), axis=1))]); nt = int(L[-1] / .0105 * 12)
    s = np.linspace(0, L[-1], nt); Cc = np.stack([np.interp(s, L, P_[:, k]) for k in range(3)], 1); Nc = np.stack([np.interp(s, L, N_[:, k]) for k in range(3)], 1)
    Tc = np.gradient(Cc, axis=0); Tc /= np.linalg.norm(Tc, axis=1, keepdims=True); Wc = np.cross(Nc, Tc); Wc /= np.linalg.norm(Wc, axis=1, keepdims=True)
    th = s / .0105 * 2 * np.pi
    coil = Cc + .013 * (np.cos(th)[:, None] * Nc + np.sin(th)[:, None] * Wc)
    coil = np.vstack([c - up * .078, coil, cq + upq * .074])
    keep(bl.tube_mesh('o_cord', coil, .0036, cordm, seg=6))


def notebook(keep, m):
    """A small black notebook, closed: two black covers, the cream edges of the pages between them, a black elastic band round it.
    Box: x across, y thickness, z up."""
    W_, H_, T_ = .250, .350, .056
    root = bl.empty('o_notebook'); keep(root)
    for yy in (-T_ / 2 + .005, T_ / 2 - .005):
        o = bl.bevel_box('o_nbcover', (W_, .010, H_), m['nb'], .004, 2, loc=(0, yy, 0)); o.parent = root
    o = bl.bevel_box('o_nbspine', (.012, T_, H_), m['nb'], .005, 2, loc=(-W_ / 2 + .006, 0, 0)); o.parent = root
    o = bl.bevel_box('o_nbpages', (W_ - .014, T_ - .016, H_ - .014), m['page'], .002, 2, loc=(.005, 0, 0)); o.parent = root
    o = bl.bevel_box('o_nbband', (.016, T_ + .006, H_ + .006), m['elastic'], .004, 2, loc=(.088, 0, 0)); o.parent = root
    return root


def wristwatch(keep, m, Mx, wr, frm):
    """A plain wristwatch on his left wrist: a steel case, a cream face with no name on it, two hands at six o'clock, a brown leather
    strap. The face sits on the back of his wrist."""
    B = np.array(Mx.col[2])[:3]; B /= np.linalg.norm(B); frm = np.asarray(frm, float); frm /= np.linalg.norm(frm)
    B = B - (B @ frm) * frm; B /= np.linalg.norm(B)
    c0 = np.asarray(wr, float) - frm * .050; ri, ro = .068, .079
    keep(bl.lathe('o_strap', [(ri, -.024), (ro, -.022), (ro, .022), (ri, .024), (ri, -.024)], m['wstrap'], seg=56, loc=tuple(c0), R=S.frame(frm)))
    pc = c0 + B * (ro + .006)
    keep(bl.lathe('o_watch', [(.001, .010), (.044, .010), (.046, .017), (.054, .017), (.058, .009), (.058, -.006), (.052, -.010), (.001, -.010)][::-1], m['wcase'], seg=48, loc=tuple(pc), R=S.frame(B)))
    keep(bl.lathe('o_dial', [(.001, .0102), (.0438, .0102), (.0438, .0114), (.001, .0114)], m['wface'], seg=48, loc=tuple(pc), R=S.frame(B)))
    twelve = np.cross(B, frm); twelve /= np.linalg.norm(twelve)
    for dirn, ln, wd in ((-twelve, .024, .0065), (twelve, .036, .0042)):          # six o'clock: the hour hand down, the minute hand up
        p0 = pc + B * .0125; pts = [p0 - dirn * .004, p0 + dirn * ln]
        keep(bl.tube_mesh('o_whand', pts, wd / 2, m['whand'], seg=6, squash=.35))
    keep(bl.lathe('o_wcrown', [(.001, .008), (.006, .008), (.006, -.008), (.001, -.008)], m['wcase'], seg=12, loc=tuple(pc + frm * .062), R=S.frame(frm)))


def hold_cap(keep, m, Mx, Y, fc, d=1.0):
    """His cap in his hand: the same cap, held to his chest behind his hand, turned so we see its band and peak."""
    hdc = OH.Head(OH.expr('neutral'), capped=True); cr = bl.empty('o_heldcap'); keep(cr)
    put_cap(hdc, m, lambda o: (setattr(o, 'parent', cr), o)[1], d)
    u1 = np.asarray(hdc.cap_n, float); u2 = np.array([0, -1.0, 0]) - (np.array([0, -1.0, 0]) @ u1) * u1; u2 /= np.linalg.norm(u2)
    a1 = -np.asarray(fc, float); a1 = np.asarray(S.rot((0, 0, 1), -30) @ a1, float); a1 /= np.linalg.norm(a1)      # the crown toward us, turned a little
    a2 = np.asarray(S.rot(a1, -25) @ (-np.asarray(Y, float)), float); a2 = a2 - (a2 @ a1) * a1; a2 /= np.linalg.norm(a2)   # the peak down and out
    Rc = np.stack([a1, a2, np.cross(a1, a2)], 1) @ np.stack([u1, u2, np.cross(u1, u2)], 0)
    cc = np.asarray(hdc.cap_o, float) + np.array([0, .66, 0]) + u1 * .16                       # the middle of the cap
    c = np.array(Mx @ Vector((0.0, .55, -.30))) - a1 * .150
    cr.matrix_world = Matrix.Translation(c.tolist()) @ Matrix(Rc.tolist()).to_4x4() @ Matrix.Scale(HS, 4) @ Matrix.Translation((-cc).tolist())
    return cr


def jumper_surface():
    """The jumper's outside (its shape before the knit), for things that lie on it."""
    b = figure(); jo = S.union(S.grow(b, .072), S.move(S.scale3(S.cone((0, 0, 1.40), (0, 0, 1.95), .400, .390), (1.0, .72, 1)), (0, .065, 0)), k=.10)
    return lambda P: S.smax(jo(P), np.float32(1.46) - P[:, 2], .02)


def whistle_lanyard(keep, m):
    """Off duty, the one piece of his uniform: his whistle on its chain, round his neck and over the jumper, hanging mid-chest."""
    f = jumper_surface()

    def onto(P, off):
        P = np.asarray(P, np.float32)
        for _ in range(6):
            d = f(P); g = S.grad(f, P, .01); g /= np.linalg.norm(g, axis=1, keepdims=True); P = P - g * (d - off)[:, None]
        return P, g
    wc = np.array([-.05, -.35, 2.20])                                    # where the whistle hangs: his chest, a touch to his right
    way = []
    for s_ in (1, -1):                                                   # down each side of his neck to the whistle
        a = np.array([s_ * .205, .06, 2.80]); b = np.array([s_ * .17, -.20, 2.60])
        way.append(S.catmull([a, b, (b + wc) / 2 + np.array([0, -.05, 0]), wc + np.array([s_ * .02, 0, .06])], 10))
    C = np.concatenate([way[0], way[1][::-1]]); P_, N_ = onto(C, .012)
    behind = [np.array([.205, .06, 2.80]), np.array([.12, .27, 2.86]), np.array([-.12, .27, 2.86]), np.array([-.205, .06, 2.80])]
    chain = M.metal('o_chainm', (.80, .80, .82), .28, .06)
    keep(bl.tube_mesh('o_chain', list(P_), .0075, chain, seg=6))
    keep(bl.tube_mesh('o_chain', [p for p in S.catmull(behind, 8)], .0075, chain, seg=6))
    p, n = onto([wc], .0)
    p, n = p[0], n[0]
    ax = np.array([0.3, 0, -1.0]); ax = ax - (ax @ n) * n; ax /= np.linalg.norm(ax); up = np.cross(n, ax); up = up if up[2] > 0 else -up
    k = 1.7                                                              # big enough to read at phone size: a whistle, not a glint
    c = p + n * .045 * k; wm = M.metal('o_whistle', (.90, .90, .92), .30, .08)
    keep(bl.lathe('o_whistle', [(.001, -.046 * k), (.021 * k, -.046 * k), (.031 * k, -.040 * k), (.034 * k, -.026 * k), (.034 * k, .026 * k), (.031 * k, .040 * k), (.021 * k, .046 * k), (.001, .046 * k)],
                  wm, seg=28, loc=tuple(c), R=S.frame(ax)))
    keep(bl.tube_mesh('o_whistle', [c + ax * .030 * k + up * .007 * k, c + ax * .100 * k + up * .007 * k], .016 * k, wm, seg=12, squash=.45))
    keep(bl.tube_mesh('o_chain', [c - ax * .040 * k, wc + np.array([0, -.02, .06])], .0075, chain, seg=6))


def swap_head(info, E, cap=False, mask='bandit', fur=1.0, detail=1.0):
    """Another head on the same neck (a new mouth shape): built beside the others, so a scene can show one at a time.
    Returns the new head's root (its objects are its children)."""
    m = info.get('m') or materials(); old = info['head']
    hr, hd = head(E, m, cap=cap, mask=mask, fur=fur, detail=detail)
    hr.parent = old.parent; hr.location = old.location; hr.scale = old.scale
    return hr


def build(E, outfit='duty', cap=True, mask=None, pose=None, parts='full', detail=1.0, fur=1.0, headrot=(0, 0, 0), root=None, pm=None, cap_tip=0.0, shrug=0.0, hunch=0.0, whistle=False):
    """The whole young man. outfit 'duty' or 'off'; parts 'full' or 'bust' (head, shoulders, no legs or hands)."""
    m = materials(); root = root or bl.empty('officer'); info = {}; d = 1 / detail

    def keep(o, p=root): o.parent = p; return o
    NK = NECK - np.array([0, .040 * hunch, .025 * shrug + .010 * hunch])                   # a shrug sinks his head, a hunch brings it forward
    neck = bl.empty('o_neck', tuple(NK), parent=root); neck.rotation_euler = [math.radians(a) for a in headrot]
    hr, hd = head(E, m, cap=cap, mask=mask if outfit == 'off' else None, fur=fur, detail=detail, cap_tip=cap_tip)
    hr.parent = neck; hr.location = tuple(HEAD - NECK); hr.scale = (HS,) * 3            # (in a shrug his head sinks a little)
    info['head'], info['hd'] = hr, hd
    if outfit == 'duty': uniform(keep, m, d, info, shrug, hunch)
    else:
        jumper(keep, m, d, info)
        if whistle: whistle_lanyard(keep, m)                            # off duty: one piece of his uniform shows
    info['m'] = m
    ps = POSES['bust' if parts == 'bust' else outfit] if pose is None else pose
    for side, k in ((1, 'l'), (-1, 'r')):
        if ps[k] == 'none': continue                                    # (a scene builds this arm itself, pose by pose)
        if ps[k] == 'cough':                                            # a polite fist to his lips, as if clearing his throat
            Rn = np.asarray(S.euler(*headrot), float); mouth = NK + Rn @ (HEAD - NECK + HS * np.array([0, -.755, -.47]))
            Yc = np.array([-side * .85, -.35, .10]); Yc /= np.linalg.norm(Yc); Xc = np.array([0, 0, -1.0]) - (np.array([0, 0, -1.0]) @ Yc) * Yc; Xc /= np.linalg.norm(Xc)
            Rc = np.stack([Xc, Yc, np.cross(Xc, Yc)], 1); hsc = .29
            T = mouth + Rn @ np.array([0, -.022, 0])                    # just touching his lips
            wcough = T - Rc @ ((COUGH_T + np.array([0, .56, 0])) * hsc)
            sh = SH * [side, 1, 1] + np.array([0, -.060 * hunch, .075 * shrug - .015 * hunch])
            dv = wcough - sh; dd = np.linalg.norm(dv); nv = dv / dd; la, lb = .52, .56         # the elbow: where an upper arm and a forearm of these lengths meet,
            pref = np.array([side * .45, -.25, -1.0]); pref = pref - (pref @ nv) * nv; pref /= np.linalg.norm(pref)    # down, and a little out to his side
            if dd < la + lb:
                a_ = (dd * dd + la * la - lb * lb) / (2 * dd); el = sh + nv * a_ + pref * math.sqrt(max(la * la - a_ * a_, 0))
            else:
                el = sh + nv * la
            pts = [tuple(sh), tuple(sh + (el - sh) * .5 + np.array([side * .05, 0, 0])), tuple(el), tuple(el + (wcough - el) * .5), tuple(wcough)]
            info['cough'] = (Yc, Rc)
        else:
            pts = [tuple(p) for p in arm_path(side, ps[k], shrug, hunch)]
        L = sleeve(keep, m, pts, side, m['navy'] if outfit == 'duty' else m['jumper'], d, .5, 'o_sleeve_' + k, knit=outfit == 'off')
        info['limb_' + k] = L
        if parts == 'bust' or (parts == 'upper' and ps[k] == 'hang'): continue
        wr = np.array(pts[-1]); frm = wr - np.array(pts[-2]); frm /= np.linalg.norm(frm)
        if outfit == 'duty':                                           # the shirt cuff shows below the sleeve, then a bony wrist
            keep(bl.lathe('o_cuff', [(.086, -.080), (.094, -.070), (.098, -.040), (.098, -.016), (.092, -.008), (.084, -.016), (.082, -.080)], m['shirt'], seg=48,
                          loc=tuple(wr), R=S.frame(frm)))
        kind = ps[k]
        if kind == 'hang':
            Mx = put_hand(keep, m, wr + frm * .03, frm + np.array([0, -.06, 0]), (-side * 1.0, .30, 0), 'hang', side > 0, d=d, fore=(wr, frm))
        elif kind == 'book':                                           # the palm toward us, the notebook in front of it, fingers round its edges
            Y = np.array([-side * .48, .10, .87]) if cap else np.array([-side * .30, -.08, .95]); Y /= np.linalg.norm(Y)
            fc = np.array([-side * .40, -.90, .16]) if cap else np.array([-side * .22, -.97, 0]); fc = fc - (fc @ Y) * Y; fc /= np.linalg.norm(fc)
            if not cap:                                                 # the back of his hand toward us, the cap behind it
                fc = np.array([side * .20, .98, 0]); fc = fc - (fc @ Y) * Y; fc /= np.linalg.norm(fc)
            Mx = put_hand(keep, m, wr + frm * .03, Y, fc, 'book' if cap else 'tray', side > 0, d=d, fore=(wr, frm))
            if cap:
                nb = notebook(keep, m)
                c = np.array(Mx @ Vector((0.05, .55, -.20))) + fc * .045
                yb = -fc; zb = Y; xb = np.cross(yb, zb); nb.matrix_world = Matrix.Translation(c.tolist()) @ Matrix(np.stack([xb, yb, zb], 1).tolist()).to_4x4()
            else:                                                       # cap off: he holds it against his chest, the crown toward us
                hold_cap(keep, m, Mx, Y, fc, d)
        elif kind in DROP:                                             # a banana pistol: three fingers round it, the index along it, the thumb up
            A = np.array([side * .86, -.48, 0.0]); A /= np.linalg.norm(A)                     # where he aims: out to his right, a little toward us
            c_, s_ = math.cos(math.radians(10)), math.sin(math.radians(10)); zz = np.array([0, 0, 1.0])
            Yh = c_ * A - s_ * zz; Xh = -c_ * zz - s_ * A; Zh = np.cross(Xh, Yh)              # the fist's hole tips forward a little
            if DROP[kind]:
                Rd = drop_rot(side, DROP[kind]); Yh, Zh = Rd @ Yh, Rd @ Zh
            Mx = put_hand(keep, m, wr + frm * .03, Yh, -Zh, 'pistol', side > 0, d=d, fore=(wr, frm))
            from . import props as PR
            pm = pm or PR.materials(); ban = bl.empty('o_banana'); keep(ban); BOW = .15                 # a well-curved one: it arcs over his finger like a barrel
            for i_, (V_, Q_, uv_, col_) in enumerate(PR.banana_geo(bow=BOW, seed=5)):
                o_ = bl.make_mesh('o_banana' + ('_skin', '_stalk')[i_], V_, Q_, pm['banana'], cols=col_, uv=uv_); o_.parent = ban
            tg = .12; sl = BOW * 4 * (1 - 2 * tg) / .56                                       # held near the stalk
            tb = np.array([1.0, 0, sl]); tb /= np.linalg.norm(tb); nb_ = np.array([-sl, 0, 1.0]); nb_ /= np.linalg.norm(nb_)
            Rb = np.stack([[-1.0, 0, 0], [0, -1.0, 0], [0, 0, 1.0]], 1) @ np.stack([tb, nb_, np.cross(tb, nb_)], 0)
            g_b = np.array([(tg - .5) * .56, 0, BOW * (1 - (2 * tg - 1) ** 2)]); hs = .29; BS = 1.36
            ban.matrix_world = Mx @ Matrix.Translation((.06, .30, -.475)) @ Matrix(Rb.tolist()).to_4x4() @ Matrix.Scale(BS / hs, 4) @ Matrix.Translation((-g_b).tolist())
            info['pistol_hand'] = Mx
        elif kind == 'cough':
            Yc, Rc = info['cough']; Mx = put_hand(keep, m, wr, Yc, -Rc[:, 2], 'cough', side > 0, d=d, fore=(wr, frm))
        elif kind == 'watch':                                          # checking the time: palm down, the watch turned up toward his eyes
            B = np.array([0, -.50, .87]); Mx = put_hand(keep, m, wr + frm * .03, frm + np.array([0, 0, -.12]), -B, 'hang', side > 0, d=d, fore=(wr, frm))
        elif kind == 'behind':                                         # behind his back, his left hand round her mug (whose hand it is reads in the mirror)
            Y = np.array([-side * .10, .42, .90]); Y /= np.linalg.norm(Y); fcm = np.array([-side * 1.0, 0, 0]); fcm = fcm - (fcm @ Y) * Y; fcm /= np.linalg.norm(fcm)
            Mx = put_hand(keep, m, wr + frm * .03, Y, fcm, 'rest', side > 0, d=d, fore=(wr, frm))
            from . import props as PR
            pm = pm or PR.materials(); mug = PR.mug(pm, 'o_mug', chipped=True, dent=.5, tea=True, steam_k=1.0, seed=3, lean=(-.05, .06)); keep(mug)
            pc = np.array(Mx @ Vector((0.0, .35, -.30))); mug.location = tuple(pc + fcm * .178 + np.array([0, 0, -.13])); mug.rotation_euler = (0, 0, math.radians(-150))
            info['tray_hand'] = Mx
        info['hand_' + k] = Mx
        if side > 0: wristwatch(keep, m, Mx, wr, frm)
    if parts == 'full':
        legs(keep, m, d, outfit)
    return root, info


# ------------------------------------------------------------------------------------------------ sitting in his dent on the steps
# He is built in his own units (4.0 tall) and set into her world (the props' and the flats') at SC: about 2.5 tall there, a head
# and a bit over her. Sitting, his root is the bottom of his dent on flats.steps (its own space, the defaults: the big dent, x -.44),
# so a scene parents the root to the steps' root (or adds the steps' location) and he sits in it. Everything below is in his units,
# measured from that point: the top step's tread is at z +.20, the middle one at -.21, the bottom one at -.60, the ground at -1.01.
SC = .70                                    # his units -> her world (P3: .62 made him barely taller than her at the door)
DENT = (-.44, .30, .625)                    # the bottom of his dent, in the steps' own space (flats.steps_sdf's defaults)
HIP0 = np.array([0, .062, 1.68])            # where his hips are when he stands (the middle of the two hip joints)
LA, LB = .58, .50                           # upper arm, forearm (shoulder to wrist)
TH, SN = .83, .70                           # thigh, shin (hip to ankle)
STEP1_Z = (.25 - DENT[2]) / SC              # the bottom step's tread, in his units from the dent
RISER2_Y = (-.22 - DENT[1]) / SC            # the middle step's riser: his heels against it
ANK = lambda x, back=0.0: (x, RISER2_Y - .245 - back, STEP1_Z + .15)   # an ankle over the bottom step, the heel at the riser
SITS = dict(                                # lean (deg forward), hips, ankles (r, l), knee spread, the mug's middle and tilt, his head
    sit_mug=dict(lean=8.0, hip=(0, -.03, .21), ank=(ANK(-.25), ANK(.27, .02)), kx=.30, mug=(0, -.66, .70), tilt=(0.0, 0.0), head=(4, 0, 0)),
    sit_hold=dict(lean=24.0, hip=(0, -.03, .21), ank=(ANK(-.24, .02), ANK(.26)), kx=.33, mug=(0, -.92, .34), tilt=(0.0, 0.0), head=(22, 0, -4)),
    sit_sip=dict(lean=6.0, hip=(0, -.03, .21), ank=(ANK(-.25), ANK(.27, .02)), kx=.30, mug=None, tilt=(32.0, 0.0), head=(-8, 0, 0)),
)


def _rx(a):
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a)); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _ik(a, b, la, lb, pole):
    """Two bones from a to b: the joint, bent toward pole."""
    a, b = np.asarray(a, float), np.asarray(b, float); d = b - a; L = np.linalg.norm(d); n = d / L; L = min(L, la + lb - 1e-3)
    x = (la * la - lb * lb + L * L) / (2 * L); h = math.sqrt(max(la * la - x * x, 0.0))
    p = np.asarray(pole, float); p = p - (p @ n) * n; p /= np.linalg.norm(p)
    return a + n * x + p * h


def sit_rig(pose='sit_mug', headrot=None, mug_r=.150 / SC, mug_h=.300 / SC):
    """The sitting pose as numbers (his units, from the bottom of his dent): the upper body's frame (stand -> sit), hips, knees,
    ankles, the mug's frame, both wrists and elbows (in his standing frame, where the arms are built). Pure: no Blender."""
    po = SITS[pose]; Rl = _rx(po['lean']); hip = np.array(po['hip'], float)
    up = np.eye(4); up[:3, :3] = Rl; up[:3, 3] = hip - Rl @ HIP0            # standing coords -> sitting coords
    to_sit = lambda p: Rl @ (np.asarray(p, float) - HIP0) + hip
    to_stand = lambda p: Rl.T @ (np.asarray(p, float) - hip) + HIP0
    hr = po['head'] if headrot is None else headrot
    out = dict(up=up, lean=po['lean'], headrot=tuple(hr), legs={})
    for sx, a in ((-1, po['ank'][0]), (1, po['ank'][1])):
        hj = hip + np.array([sx * .175, 0, 0]); an = np.array(a, float)
        kn = _ik(hj, an, TH, SN, (sx * po['kx'], -.35, 1.0))
        out['legs'][sx] = (hj, kn, an)
    # the mug: its base's middle and its axis; for a sip, its rim at his lips
    if po['mug'] is not None:
        c = np.array(po['mug'], float); ax = np.array([0, 0, 1.0])
    else:
        Rn = np.asarray(S.euler(*hr), float); NK = to_sit(NECK)
        lips = NK + Rl @ Rn @ (HEAD - NECK + HS * np.array([0, -.80, -.47]))
        tl = math.radians(po['tilt'][0]); ax = np.array([0, math.sin(tl), math.cos(tl)])      # its top tipped toward him
        near = np.array([0, math.cos(tl), -math.sin(tl)])                                      # the rim's side nearest him
        c = lips + np.array([0, -.02, -.02]) - near * mug_r - ax * mug_h * .5
    base = c - ax * mug_h * .5
    out['mug'] = (base, ax)
    # the hands round its body, a little under its middle: palms to its sides, fingers round the front, thumbs up
    for side in (1, -1):
        sd = np.array([1.0, 0, 0]); fw = np.cross(ax, sd); fw = -fw if fw[1] > 0 else fw           # fw: the mug's front (away from him)
        wr = base + ax * mug_h * .40 + sd * side * (mug_r + .055) - fw * .15
        Y = fw * .93 - sd * side * .30 + ax * .05; Y /= np.linalg.norm(Y)
        fc = -sd * side
        wr_s = to_stand(wr); sh = SH * [side, 1, 1]
        el = _ik(sh, wr_s, LA, LB, Rl.T @ np.array([side * .55, .30, -1.0]))
        out['arm_' + ('l' if side > 0 else 'r')] = dict(sh=sh, el=el, wr=wr_s, Y=Rl.T @ Y, fc=Rl.T @ fc)
    out['to_sit'] = to_sit; out['to_stand'] = to_stand
    return out


def sit(E, pose='sit_mug', outfit='duty', cap=True, mask=None, headrot=None, mug=True, tea=True, steam_k=0.0, detail=1.0, fur=1.0, pm=None, cap_tip=0.0, mug_yaw=-120.0):
    """Him sitting in his dent on the steps, a mug in both hands. pose: 'sit_mug' (the mug up at his chest, about to drink),
    'sit_hold' (leaning on his knees, the mug held low between them, not drunk), 'sit_sip' (the mug tipped to his lips).
    Returns (root, info): the root sits at DENT, scaled SC; parent it to flats.steps' root and he's in his dent.
    The mug is his (props.HIS), world size; tea: full; steam_k: 0 cold .. 1 steaming; mug_yaw: where its handle points (deg)."""
    from . import props as PR
    m = materials(); root = bl.empty('officer_sit'); info = {}; d = 1 / detail
    rig = sit_rig(pose, headrot); info['rig'] = rig
    up = bl.empty('o_up', parent=root); up.matrix_basis = Matrix(rig['up'].tolist())

    def keep(o, p=root): o.parent = p; return o

    def kup(o): o.parent = up; return o
    neck = bl.empty('o_neck', tuple(NECK), parent=up); neck.rotation_euler = [math.radians(a) for a in rig['headrot']]
    hr, hd = head(E, m, cap=cap, mask=mask if outfit == 'off' else None, fur=fur, detail=detail, cap_tip=cap_tip)
    hr.parent = neck; hr.location = tuple(HEAD - NECK); hr.scale = (HS,) * 3
    info['head'], info['hd'] = hr, hd
    if outfit == 'duty': uniform(kup, m, d, info)
    else: jumper(kup, m, d, info)
    for side, k in ((1, 'l'), (-1, 'r')):
        a = rig['arm_' + k]; sh, el, wr = a['sh'], a['el'], a['wr']
        pts = [tuple(sh), tuple(sh + (el - sh) * .5 + np.array([side * .04, 0, 0])), tuple(el), tuple(el + (wr - el) * .5), tuple(wr)]
        L = sleeve(kup, m, pts, side, m['navy'] if outfit == 'duty' else m['jumper'], d, .5, 'o_sleeve_' + k, knit=outfit == 'off'); info['limb_' + k] = L
        frm = wr - np.array(pts[-2]); frm /= np.linalg.norm(frm)
        if outfit == 'duty':
            kup(bl.lathe('o_cuff', [(.086, -.080), (.094, -.070), (.098, -.040), (.098, -.016), (.092, -.008), (.084, -.016), (.082, -.080)], m['shirt'], seg=48, loc=tuple(wr), R=S.frame(frm)))
        Mx = put_hand(kup, m, wr + frm * .03, a['Y'], a['fc'], 'wrap', side > 0, d=d, fore=(wr, frm)); info['hand_' + k] = Mx
        if side > 0: wristwatch(kup, m, Mx, wr, frm)
    # legs: thighs forward from the hips, knees up a little, shins down to his boots on the bottom step
    mat = m['navy'] if outfit == 'duty' else m['cord']; hemk = .25 if outfit == 'duty' else .12
    for sx, (hj, kn, an) in rig['legs'].items():
        u = (kn - an) / np.linalg.norm(kn - an); hem_p = an + u * hemk
        pts = [hj, hj + (kn - hj) * .55, kn, kn + (hem_p - kn) * .5, hem_p]
        L = G.Limb([tuple(p) for p in pts], [.150, .132, .114, .106, .105], smooth=8, k=.03)
        sof = G.soft_folds(L, .009, seed=21 + sx)
        bk = G.elbow_folds(L, float(np.linalg.norm(kn - hj)), np.array([0, .3, -1.0]), amp=.018, width=.20, n=4, seed=3 + sx)
        cut = lambda Pp, L=L, hp=hem_p.astype(np.float32), u=u.astype(np.float32): S.smax(L.f(Pp), ((hp - Pp) @ u).astype(np.float32), .015)
        lo_ = (L.P - L.R[:, None]).min(0) - .08; hi_ = (L.P + L.R[:, None]).max(0) + .08
        keep(bl.sculpt('o_leg', cut, tuple(lo_), tuple(hi_), .0115 * d, mat, disp=lambda Pp, N, sof=sof, bk=bk: sof(Pp, N) + bk(Pp, N), uv=L.uv))
        keep(bl.tube_mesh('o_sock', [an - np.array([0, 0, .03]), hem_p + u * .03], .092, m['sock'], seg=24))
        # the boot, flat on the step, toes out a little: built where it stands, then moved under this ankle
        Mb = Matrix.Translation((float(an[0]), float(an[1]) + .04, float(an[2]) - .15)) @ Matrix.Translation((-sx * .202, -.040, 0))
        boot(lambda o, Mb=Mb: keep((setattr(o, 'matrix_world', Mb @ o.matrix_world), o)[1]), m, d, sx, outfit)
    hp = np.array(SITS[pose]['hip'], float)
    keep(bl.sculpt('o_seat', S.ellip((0, hp[1] + .07, hp[2] - .02), (.33, .23, .17)), (-.5, hp[1] - .3, hp[2] - .3), (.5, hp[1] + .4, hp[2] + .3), .0125 * d, mat, uv=cyl_uv(.5)))
    # the mug: his, world size, both hands round it
    if mug:
        pm = pm or PR.materials(); mg = PR.mug(pm, 'o_sitmug', tea=tea, steam_k=steam_k, seed=1, lean=(-.02, .03), **PR.HIS)
        base, ax = rig['mug']; zr = Vector((0, 0, 1)).rotation_difference(Vector(ax.tolist())).to_matrix().to_4x4()
        mg.matrix_world = Matrix.Translation(base.tolist()) @ zr @ Matrix.Rotation(math.radians(mug_yaw), 4, 'Z') @ Matrix.Scale(1 / SC, 4); keep(mg); info['mug'] = mg
    root.location = DENT; root.scale = (SC,) * 3; root['pose'] = pose
    return root, info
