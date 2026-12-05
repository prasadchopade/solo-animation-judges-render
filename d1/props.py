# THE FRIDAY ROBBER, the props. Every shape and surface is made here by formula: no photos, scans or models from anyone else.
# Units are the theatre's (stage floor z = 0; Frank is about 3.3 tall, the grandmother about 2.2). Like puppet props they are
# about twice life size against her, so they read at phone size: a mug is .30 across and .27 tall, the banana .60 long.
#   materials(tm)            the props' shared materials (tm: the theatre's, for its brass)
#   mug(pm, ...)             white enamel, a dark blue rolled rim and handle; one is chipped (black iron shows) and dented;
#                            tea in it, steam over it. Stands on z = 0, its handle toward +X.
#   steam(...)               soft wisps: crossed translucent ribbons. k thins them (1 full, 0 gone); the node 'steam_k' animates it
#   steam_t(root, base, t, ...)  steam that moves (P2): a pure function of time, rising and thinning; emission and transparency
#                            only, lit per point by the scene script, so it renders alone as an exact layer (steam_anim_mat)
#   banana(pm)               ripe, a few freckles, the stalk;  evidence(pm) the same banana bagged and tagged EXHIBIT A
#   handbag(pm)              worn leather, a brass frame and kiss clasp, a handle; the two mugs poking out of its mouth
#   glove(pm, pose, left)    the teller's white cotton glove (no arm);  teller(pm, pose, at, bell) the two of them at the window
#   desk_bell(pm)            the bank's brass bell; returns (root, the plunger's top)
import numpy as np, bpy, math
from mathutils import Matrix, Vector
from jl import bl, sdf as S, mats as M, hand as H
from jl.sdf import srgb
from jl.post import _blur1

R = math.radians
FONT = 'fonts/BarlowCondensed-Bold.ttf'


def unit(v):
    v = np.asarray(v, float); return v / max(np.linalg.norm(v), 1e-12)


def lin(im):
    """PIL picture -> linear float array"""
    return (np.asarray(im, np.float32)[..., :3] / 255.0) ** 2.2


def image_rgba(name, rgb, a):
    """numpy H x W x 3 (linear) and H x W alpha -> a Blender image with its alpha."""
    h, w = rgb.shape[:2]; im = bpy.data.images.new(name, w, h, alpha=True, float_buffer=True, is_data=True)
    x = np.ones((h, w, 4), np.float32); x[..., :3] = rgb[::-1]; x[..., 3] = a[::-1]
    im.pixels.foreach_set(x.ravel()); im.alpha_mode = 'STRAIGHT'; im.update(); im.pack(); return im


def tris(Q):
    """quads -> triangles"""
    Q = np.asarray(Q); return np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])


# ------------------------------------------------------------------------------------------------ materials
def materials(tm=None):
    pm = {}
    pm['brass'] = (tm or {}).get('brass') or M.metal('p_brass', (.80, .55, .24), .20, .12, dark=(.42, .26, .10))
    pm['brass_b'] = M.metal('p_brass_b', (.88, .64, .30), .11, .07, dark=(.56, .37, .14))
    pm['tea'] = tea_mat()
    pm['banana'] = banana_mat()
    pm['stalk'] = stalk_mat()
    pm['twine'] = M.felt('p_twine', srgb('#c3a771'), scale=7, sheen=.4)
    pm['japan'] = M.glossblack('p_japan', (.010, .009, .010), .16, coat=.7)
    pm['ivory'] = M.plain('p_ivory', srgb('#efe6cf'), .25, coat=.6, sss=.1)
    pm['leather'] = bag_leather('p_bag')
    pm['lining'] = M.plain('p_lining', srgb('#9c4f58'), .45, sheen=.6, bump_s=.15, scale=5)
    pm['glove'] = glove_mat()
    pm['glove_fz'] = M.fibre('p_glove_fz', .9, .6, color=(.80, .79, .76))
    return pm


def enamel_mat(name, h, r=.15, chip=None, allblue=False, old=False, blue='#0f2a6e', white='#f7f9fc', scuff=None):
    """Old enamel over steel: a glassy skin, the rolled lip and the foot dark blue, tiny dark specks, a chip (angle round the
    mug from +X in degrees, size) that shows black iron and the dark ground coat round the break; scuff = (angle, height as a
    fraction of h, half width, half height): a patch rubbed through to the dark ground coat in streaks."""
    m, t = M.new(name); co = M.coord(t); sp = M.nd(t, 'ShaderNodeSeparateXYZ', {0: co}); x, y, z = sp.outputs[0], sp.outputs[1], sp.outputs[2]
    n1 = M.noise(t, co, 24, 3, .6); wob = M.mth(t, 'MULTIPLY', M.mth(t, 'SUBTRACT', M.noise(t, co, 9, 2, .5).outputs[0], .5), .007)
    if allblue: bm = 1.0
    else:
        rim = M.mth(t, 'GREATER_THAN', M.mth(t, 'ADD', z, wob), h - .031); foot = M.mth(t, 'LESS_THAN', M.mth(t, 'SUBTRACT', z, wob), .0130); bm = M.mth(t, 'MAXIMUM', rim, foot)
    w0 = srgb('#f1f2f2' if old else white); wt = tuple(c * (.93 if old else .96) for c in w0), w0
    col = M.mixc(t, bm, M.mixc(t, n1.outputs[0], *wt), srgb(blue))
    vo = M.nd(t, 'ShaderNodeTexVoronoi', {'Vector': co, 'Scale': 30.0}, feature='F1'); cr = M.nd(t, 'ShaderNodeSeparateColor', {0: vo.outputs['Color']}).outputs[0]
    spk = M.mth(t, 'MULTIPLY', M.mth(t, 'LESS_THAN', vo.outputs['Distance'], .12), M.mth(t, 'GREATER_THAN', cr, .962 if old else 1.1))
    col = M.mixc(t, spk, col, (.025, .022, .024))
    if old:                                                                       # a little grey where hands and shelves rub
        g = M.mth(t, 'MULTIPLY', M.maprange(t, M.noise(t, co, 5, 3, .6).outputs[0], .58, .78), .22)
        col = M.mixc(t, g, col, srgb('#c4c2bc'))
    rg = M.maprange(t, n1.outputs[0], .3, .7, .30, .42); coat = .45; metal = 0.0; height = M.noise(t, co, 150, 3, .6)   # old enamel: satin, not chrome
    if chip is not None:
        a0, size = R(chip[0]), chip[1]
        xr = M.mth(t, 'ADD', M.mth(t, 'MULTIPLY', x, math.cos(a0)), M.mth(t, 'MULTIPLY', y, math.sin(a0)))
        yr = M.mth(t, 'SUBTRACT', M.mth(t, 'MULTIPLY', y, math.cos(a0)), M.mth(t, 'MULTIPLY', x, math.sin(a0)))
        arc = M.mth(t, 'MULTIPLY', M.mth(t, 'ARCTAN2', yr, xr), r)                 # along the rim, from the chip's middle
        dz = M.mth(t, 'MULTIPLY', M.mth(t, 'SUBTRACT', h + .003, z), 1.45)          # down from the top of the lip: a flake, wider than deep
        d = M.mth(t, 'SQRT', M.mth(t, 'ADD', M.mth(t, 'MULTIPLY', arc, arc), M.mth(t, 'MULTIPLY', dz, dz)))
        j1 = M.mth(t, 'MULTIPLY', M.mth(t, 'SUBTRACT', M.noise(t, co, 40, 2, .5).outputs[0], .5), .040)
        fv = M.nd(t, 'ShaderNodeTexVoronoi', {'Vector': co, 'Scale': 75.0}, feature='DISTANCE_TO_EDGE')                  # a broken, faceted edge
        j2 = M.mth(t, 'MULTIPLY', M.maprange(t, fv.outputs['Distance'], 0, .5), .022)
        dj = M.mth(t, 'ADD', M.mth(t, 'ADD', d, j1), j2)
        cm = M.mth(t, 'LESS_THAN', dj, size); ring = M.mth(t, 'MULTIPLY', M.mth(t, 'LESS_THAN', dj, size + .0028), M.mth(t, 'SUBTRACT', 1.0, cm))
        iron = M.mixc(t, M.maprange(t, M.noise(t, co, 80, 3, .6).outputs[0], .78, .90).outputs[0], (.006, .007, .011), srgb('#2a1a10'))   # the black ground coat
        col = M.mixc(t, ring, col, srgb('#e3e1da')); col = M.mixc(t, cm, col, iron)                                                      # the white enamel's broken lip
        rg = M.mth(t, 'ADD', M.mth(t, 'MULTIPLY', rg, M.mth(t, 'SUBTRACT', 1.0, cm)), cm)
        coat = M.mth(t, 'MULTIPLY', M.mth(t, 'SUBTRACT', 1.0, cm), .45); metal = 0.0
        b = M.bump(t, M.mth(t, 'SUBTRACT', 1.0, cm), .7, .0022, M.bump(t, height, .05, .0016))
    else: b = M.bump(t, height, .05, .0016)
    if scuff is not None:
        a1, zc, sw, shh = R(scuff[0]), scuff[1] * h, scuff[2], scuff[3]
        xr = M.mth(t, 'ADD', M.mth(t, 'MULTIPLY', x, math.cos(a1)), M.mth(t, 'MULTIPLY', y, math.sin(a1)))
        yr = M.mth(t, 'SUBTRACT', M.mth(t, 'MULTIPLY', y, math.cos(a1)), M.mth(t, 'MULTIPLY', x, math.sin(a1)))
        u = M.mth(t, 'DIVIDE', M.mth(t, 'MULTIPLY', M.mth(t, 'ARCTAN2', yr, xr), r), sw); v = M.mth(t, 'DIVIDE', M.mth(t, 'SUBTRACT', z, zc), shh)
        e = M.mth(t, 'ADD', M.mth(t, 'ADD', M.mth(t, 'MULTIPLY', u, u), M.mth(t, 'MULTIPLY', v, v)), M.mth(t, 'MULTIPLY', M.mth(t, 'SUBTRACT', M.noise(t, co, 22, 3, .6).outputs[0], .5), 1.2))
        streak = M.noise(t, M.nd(t, 'ShaderNodeVectorMath', {0: co, 1: (5.0, 5.0, 150.0)}, operation='MULTIPLY'), 1.0, 4, .65, .5)   # fine scratches running round the mug
        sm = M.mth(t, 'MULTIPLY', M.maprange(t, e, 1.0, .30), M.maprange(t, streak.outputs[0], .52, .64))
        col = M.mixc(t, M.mth(t, 'MULTIPLY', sm, .80), col, srgb('#3b404c')); rg = M.mth(t, 'ADD', M.mth(t, 'MULTIPLY', rg, M.mth(t, 'SUBTRACT', 1.0, sm)), M.mth(t, 'MULTIPLY', sm, .85))
        coat = M.mth(t, 'MULTIPLY', coat, M.mth(t, 'SUBTRACT', 1.0, M.mth(t, 'MULTIPLY', sm, .9)))
    M.out(t, M.principled(t, color=col, rough=rg, metal=metal, spec=.22, coat=coat, coat_rough=.10, normal=b)); return m


def tea_mat(name='p_tea'):
    """Strong tea with milk."""
    m, t = M.new(name); co = M.coord(t); n = M.noise(t, co, 16, 3, .6)
    col = M.mixc(t, n.outputs[0], srgb('#6e3c1a'), srgb('#8a5428'))
    M.out(t, M.principled(t, color=col, rough=.05, spec=.5, sss=.25, sss_r=(1, .45, .2), sss_s=.02, normal=M.bump(t, M.noise(t, co, 50, 2, .5), .03, .002))); return m


def steam_mat(name, k=1.0, col=(1.0, .95, .88)):
    """Breath of steam: clear at the cup, thickest a little above it, gone at the top; soft at its edges, broken into wisps."""
    m, t = M.new(name); uv = M.attr(t, 'uv2', 'Vector'); sp = M.nd(t, 'ShaderNodeSeparateXYZ', {0: uv}); u, v = sp.outputs[0], sp.outputs[1]
    across = M.mth(t, 'POWER', M.mth(t, 'SINE', M.mth(t, 'MULTIPLY', u, math.pi)), 2.6)
    rise = M.mth(t, 'MULTIPLY', M.maprange(t, v, .0, .16, smooth=True), M.mth(t, 'POWER', M.mth(t, 'SUBTRACT', 1.0, v), 1.5))
    co = M.coord(t); wisp = M.noise(t, co, 6.0, 4, .62, 1.4); br = M.maprange(t, wisp.outputs[0], .30, .74, .20, 1.0, smooth=True)
    kk = M.nd(t, 'ShaderNodeValue'); kk.outputs[0].default_value = k; kk.name = 'steam_k'; kk.label = 'steam_k'
    a = M.mth(t, 'MULTIPLY', M.mth(t, 'MULTIPLY', across, rise), br); a = M.mth(t, 'MULTIPLY', a, M.mth(t, 'MULTIPLY', kk.outputs[0], .30), clamp=True)
    em = M.nd(t, 'ShaderNodeEmission', {0: (*col, 1), 1: .32}); tl = M.nd(t, 'ShaderNodeBsdfTranslucent', {0: (*col, 1)})
    add = M.nd(t, 'ShaderNodeAddShader', {0: em, 1: tl}); tr = M.nd(t, 'ShaderNodeBsdfTransparent')
    M.out(t, M.nd(t, 'ShaderNodeMixShader', {0: a, 1: tr, 2: add})); return m


def banana_mat(name='p_banana'):
    """The skin: its painted colour (vertex colour), sugar freckles in uneven clusters, most of them toward the two ends and few
    in the middle, every one a different size and a little out of round; a waxy sheen. (Local X runs along the fruit, -.28 to .28.)"""
    m, t = M.new(name); base = M.attr(t, 'Col'); co = M.coord(t); sp = M.nd(t, 'ShaderNodeSeparateXYZ', {0: co})
    ends = M.maprange(t, M.mth(t, 'ABSOLUTE', sp.outputs[0]), .07, .25)                 # 0 in the middle, 1 toward either end
    clus = M.maprange(t, M.noise(t, co, 7.0, 3, .6).outputs[0], .52, .66)              # patches where they gather
    dens = M.mth(t, 'ADD', M.mth(t, 'MULTIPLY', ends, .80), M.mth(t, 'MULTIPLY', clus, .45), clamp=True)
    wco = M.nd(t, 'ShaderNodeVectorMath', {0: co, 1: M.nd(t, 'ShaderNodeVectorMath', {0: M.noise(t, co, 26, 2, .5).outputs['Color'], 3: .011}, operation='SCALE')}, operation='ADD')   # out of round
    vo = M.nd(t, 'ShaderNodeTexVoronoi', {'Vector': wco, 'Scale': 64.0}, feature='F1'); cr = M.nd(t, 'ShaderNodeSeparateColor', {0: vo.outputs['Color']})
    keep = M.mth(t, 'LESS_THAN', cr.outputs[0], M.mth(t, 'MULTIPLY', dens, .30))
    rad = M.maprange(t, M.mth(t, 'POWER', cr.outputs[1], 2.2), 0, 1, .05, .34)                   # most small, a few big
    spot = M.mth(t, 'MULTIPLY', M.mth(t, 'LESS_THAN', vo.outputs['Distance'], rad), keep)
    soft = M.mth(t, 'MULTIPLY', M.maprange(t, vo.outputs['Distance'], M.mth(t, 'ADD', rad, .18), rad), keep)
    vo2 = M.nd(t, 'ShaderNodeTexVoronoi', {'Vector': wco, 'Scale': 190.0}, feature='F1'); cr2 = M.nd(t, 'ShaderNodeSeparateColor', {0: vo2.outputs['Color']})
    spk = M.mth(t, 'MULTIPLY', M.mth(t, 'LESS_THAN', vo2.outputs['Distance'], M.maprange(t, cr2.outputs[1], 0, 1, .10, .24)), M.mth(t, 'LESS_THAN', cr2.outputs[0], M.mth(t, 'MULTIPLY', M.mth(t, 'MULTIPLY', dens, clus), .45)))   # specks, in the clusters
    col = M.mixc(t, M.mth(t, 'MULTIPLY', soft, .40), base, srgb('#9a6a1e')); col = M.mixc(t, M.mth(t, 'MULTIPLY', spot, .92), col, srgb('#3a2010')); col = M.mixc(t, M.mth(t, 'MULTIPLY', spk, .80), col, srgb('#4a2a12'))
    n = M.noise(t, co, 90, 3, .6); b = M.bump(t, n, .10, .002); b = M.bump(t, M.noise(t, co, 14, 3, .5), .12, .01, b)
    M.out(t, M.principled(t, color=col, rough=M.maprange(t, n.outputs[0], .3, .7, .36, .52), spec=.4, coat=.12, coat_rough=.25, sss=.05, sss_r=(1, .8, .3), sss_s=.01, normal=b)); return m


def stalk_mat(name='p_stalk'):
    """The banana's stalk: matte and fibrous, its colour from the vertices (green at the fruit, brown, a dark cut tip)."""
    m, t = M.new(name); co = M.coord(t); n = M.noise(t, M.nd(t, 'ShaderNodeVectorMath', {0: co, 1: (40.0, 40.0, 40.0)}, operation='MULTIPLY'), 1.0, 3, .6)
    M.out(t, M.principled(t, color=M.attr(t, 'Col'), rough=.86, spec=.15, normal=M.bump(t, n, .25, .003))); return m


def bag_leather(name, col='#3a1d12', worn='#7a5236'):
    """Old handbag leather: polished once, rubbed pale on its edges and corners, fine pores, creases."""
    m, t = M.new(name); co = M.coord(t); geo = M.nd(t, 'ShaderNodeNewGeometry')
    pt = M.maprange(t, geo.outputs['Pointiness'], .502, .535)
    n1 = M.noise(t, co, 4.5, 4, .6); n2 = M.noise(t, co, 24, 4, .65, .5); n3 = M.noise(t, co, 1.6, 3, .5)
    rub = M.mth(t, 'MAXIMUM', M.mth(t, 'MULTIPLY', pt, M.maprange(t, n2.outputs[0], .28, .56)), M.mth(t, 'MULTIPLY', M.maprange(t, n1.outputs[0], .60, .74), .75), clamp=True)
    c0 = srgb(col); base = M.mixc(t, n1.outputs[0], tuple(c * .70 for c in c0), tuple(min(1, c * 1.40) for c in c0)); base = M.mixc(t, M.maprange(t, n3.outputs[0], .35, .65).outputs[0], base, tuple(c * 1.3 for c in c0)); c = M.mixc(t, rub, base, srgb(worn))
    po = M.nd(t, 'ShaderNodeTexVoronoi', {'Vector': co, 'Scale': 190.0}, feature='DISTANCE_TO_EDGE')
    wr = M.noise(t, M.nd(t, 'ShaderNodeVectorMath', {0: co, 1: (2.0, 2.0, 7.0)}, operation='MULTIPLY'), 2.0, 5, .65, .6)
    b = M.bump(t, M.maprange(t, po.outputs['Distance'], 0, .12), .22, .0012); b = M.bump(t, wr, .30, .008, b); b = M.bump(t, n1, .30, .02, b)
    M.out(t, M.principled(t, color=c, rough=M.maprange(t, rub, 0, 1, .52, .80), spec=.30, coat=.08, coat_rough=.35, normal=b)); return m


def glove_mat(name='p_glove'):
    """White cotton gloves, a bit grey where they work: colour from the vertices, a fine knit, soft sheen."""
    m, t = M.new(name); co = M.coord(t); base = M.attr(t, 'Col')
    kn = M.noise(t, co, 170, 3, .7); n1 = M.noise(t, co, 8, 3, .6)
    c = M.mixc(t, 1.0, base, M.ramp(t, n1, [(.3, (.93, .93, .94)), (.7, (1.03, 1.03, 1.03))]), 'MULTIPLY')
    b = M.bump(t, kn, .30, .004); b = M.bump(t, n1, .15, .02, b)
    M.out(t, M.principled(t, color=c, rough=.86, spec=.25, sheen=.7, sheen_rough=.35, sss=.06, sss_r=(1, 1, 1), sss_s=.01, normal=b)); return m


# ------------------------------------------------------------------------------------------------ the mugs
def lathe_geo(pr, seg=128):
    pr = np.asarray(pr, float); n = len(pr); th = np.linspace(0, 2 * np.pi, seg, endpoint=False); a = np.arange(seg); b = (a + 1) % seg
    V = np.stack([pr[:, None, 0] * np.cos(th), pr[:, None, 0] * np.sin(th), np.repeat(pr[:, None, 1], seg, 1)], -1).reshape(-1, 3)
    Q = np.concatenate([np.stack([i * seg + a, i * seg + b, (i + 1) * seg + b, (i + 1) * seg + a], 1) for i in range(n - 1)])
    return V, Q


def mug_profile(r=.150, h=.280, lip=.0095, wall=.0105):
    """(radius, z): the middle of the base, out and up the outside, round the rolled lip, down the inside, in to the middle."""
    rb = r * .955; rw = lambda z: rb + (r - rb) * z / h; ri = lambda z: rw(z) - wall
    P = [(.001, .010), (rb - .030, .010), (rb - .012, .004), (rb - .004, .0), (rb + .0005, .005), (rw(.016), .016)]
    P += [(rw(z), z) for z in np.linspace(.030, h - 2.2 * lip, 24)]
    cx, cz = r + .2 * lip, h - lip
    P += [(cx + lip * math.cos(a), cz + lip * math.sin(a)) for a in np.radians(np.linspace(-95, 170, 22))]
    P += [(ri(z), z) for z in np.linspace(h - 1.5 * lip, .032, 22)] + [(rb - wall - .012, .020), (.001, .020)]
    return P, rw, ri


def dent_off(th, z, dents, r):
    off = np.zeros(np.broadcast(th, z).shape)
    for a, zc, sa, sz, d in dents:
        da = np.angle(np.exp(1j * (th - R(a)))); off = off + d * np.exp(-((da * r) / sa) ** 2 - ((z - zc) / sz) ** 2)
    return off


def tea_geo(rad, z, na=144, nr=12, men=.0025):
    th = np.linspace(0, 2 * np.pi, na, endpoint=False); Rb = rad(th); V = [np.array([[0.0, 0.0, z]])]
    for k in np.linspace(0, 1, nr + 1)[1:]: V.append(np.stack([k * Rb * np.cos(th), k * Rb * np.sin(th), np.full(na, z + men * k ** 10)], 1))
    a = np.arange(na); b = (a + 1) % na; T_ = [np.stack([np.zeros(na, int), 1 + a, 1 + b], 1)]
    for i in range(nr - 1): T_.append(tris(np.stack([1 + i * na + a, 1 + (i + 1) * na + a, 1 + (i + 1) * na + b, 1 + i * na + b], 1))[:, ::-1])
    return np.concatenate(V), np.concatenate(T_)


def steam(base, r=.09, n=3, height=.55, k=1.0, seed=0, lean=(0.0, 0.0), name='steam', mat=None):
    """Wisps rising from base (the tea's middle): n of them, each two ribbons crossed so it reads from any side; they sway,
    turn and widen as they rise. Returns the objects."""
    rng = np.random.default_rng(seed); mat = mat or steam_mat(name + '_m', k); out = []
    for i in range(n):
        a0 = rng.uniform(0, 2 * np.pi); rr = r * math.sqrt(rng.uniform(0, .45)); p0 = np.array(base, float) + (rr * math.cos(a0), rr * math.sin(a0), .002)
        hh = height * rng.uniform(.72, 1.08) * (.62 + .38 * min(k, 1)); ns = 48; t = np.linspace(0, 1, ns); ph = rng.uniform(0, 6.3, 3); amp = rng.uniform(.038, .068)
        C = np.stack([p0[0] + amp * np.sin(ph[0] + t * rng.uniform(4, 7)) * t ** .8 + lean[0] * t ** 1.6, p0[1] + amp * .9 * np.sin(ph[1] + t * rng.uniform(3.5, 6)) * t ** .8 + lean[1] * t ** 1.6, p0[2] + hh * t], 1)
        wd = (.030 + .125 * t ** .8) * rng.uniform(.8, 1.15)
        for c in range(2):
            tw = ph[2] + c * np.pi / 2 + t * rng.uniform(1.2, 3.0); sd = np.stack([np.cos(tw), np.sin(tw), 0 * t], 1); nr = np.stack([-np.sin(tw), np.cos(tw), 0 * t], 1)
            nu = 7; V, uv = [], []
            for j in range(nu):
                f = j / (nu - 1) - .5; V.append(C + sd * (f * wd)[:, None] + nr * (.18 * wd * (f * f - .08))[:, None]); uv.append(np.stack([np.full(ns, j / (nu - 1)), t], 1))
            Q = np.concatenate([np.stack([j * ns + np.arange(ns - 1), j * ns + np.arange(1, ns), (j + 1) * ns + np.arange(1, ns), (j + 1) * ns + np.arange(ns - 1)], 1) for j in range(nu - 1)])
            o = bl.make_mesh(name, np.concatenate(V), Q, mat, uv=np.concatenate(uv)); o.visible_shadow = False; out.append(o)
    return out


def mug(pm, name='mug', chipped=False, dent=0.0, tea=False, steam_k=0.0, seed=0, r=.150, h=.280, chip=(-112, .066), lean=(0.0, 0.0), steam_h=.55, scuff=None):
    """One enamel mug standing on z = 0, its handle toward +X. chipped: a chip in the rim (angle from the handle, size) and an
    older skin. dent: how dented (0 round, 1 the old one). tea: full of tea. steam_k: 0 none, 1 full; lean: where it drifts."""
    root = bl.empty(name); pr, rw, ri = mug_profile(r, h); V, Q = lathe_geo(pr, 144)
    dents = [(-66, .46 * h, .060, .058, .032 * dent), (-38, .78 * h, .030, .028, .010 * dent), (-95, .18 * h, .040, .030, .012 * dent), (150, .26 * h, .040, .030, .008 * dent)] if dent else []
    if dents:
        th = np.arctan2(V[:, 1], V[:, 0]); rr = np.hypot(V[:, 0], V[:, 1]); off = dent_off(th, V[:, 2], dents, r); k = np.where(rr > .05, (rr - off) / np.maximum(rr, 1e-9), 1.0)
        k = k * np.where(rr > .05, 1 + .0035 * dent * np.sin(2 * th + 1.3), 1.0); V = V * np.stack([k, k, np.ones_like(k)], 1)
    o = bl.make_mesh(name + '_body', V, Q, enamel_mat(name + '_enamel', h, r, chip if chipped else None, old=chipped, scuff=scuff)); o.parent = root
    hp = [(rw(.80 * h) - .006, 0, .80 * h), (r + .055, 0, .845 * h), (r + .098, 0, .74 * h), (r + .104, 0, .52 * h), (r + .086, 0, .35 * h), (r + .042, 0, .275 * h), (rw(.26 * h) - .006, 0, .265 * h)]
    o = bl.tube_mesh(name + '_handle', S.catmull(hp, 10), .0155, enamel_mat(name + '_blue', h, r, allblue=True, old=chipped), seg=18, squash=.45); o.parent = root
    if tea:
        zt = h - .036; Vt, Tt = tea_geo(lambda th: ri(zt) - (dent_off(th, zt, dents, r) if dents else 0) - .0012, zt)
        o = bl.make_mesh(name + '_tea', Vt, Tt, pm['tea']); o.parent = root
        if steam_k > 0:
            for s in steam((0, 0, zt), ri(zt) * .7, 3, steam_h, steam_k, seed + 7, lean, name + '_steam'): s.parent = root
    return root


# ------------------------------------------------------------------------------------------------ steam that moves (P2)
def steam_anim_mat(name='p_steam_t'):
    """Steam for moving pictures. Only emission and transparency, so how much it covers is exact, not sampled: every picture of it
    is clean, alone over a transparent film or inside the whole picture, and the two agree. The scene's light reaches it through
    the per-point colour 'Col' (the scene script works it out from the lamps). Per point: 'sd' how dense (the plume's shape, the
    thinning, the strength), 'brk' how broken into gaps, 'nco' and 'nw' where the turbulence is (it rises, and slowly changes).
    uv2 = (across, along)."""
    m, t = M.new(name)
    u = M.nd(t, 'ShaderNodeSeparateXYZ', {0: M.attr(t, 'uv2', 'Vector')}).outputs[0]
    across = M.mth(t, 'POWER', M.mth(t, 'SINE', M.mth(t, 'MULTIPLY', u, math.pi)), 2.0)
    brk = M.attr(t, 'brk', 'Fac')
    wisp = M.nd(t, 'ShaderNodeTexNoise', {'Vector': M.attr(t, 'nco', 'Vector'), 'W': M.attr(t, 'nw', 'Fac'), 'Scale': 6.0, 'Detail': 4.0, 'Roughness': .62, 'Distortion': 1.4}, noise_dimensions='4D')
    br = M.nd(t, 'ShaderNodeMapRange', {0: wisp.outputs[0], 1: M.mth(t, 'MULTIPLY_ADD', brk, .20, .30), 2: M.mth(t, 'MULTIPLY_ADD', brk, .08, .74),
                                        3: M.mth(t, 'MULTIPLY_ADD', brk, -.20, .20), 4: 1.0}, interpolation_type='SMOOTHSTEP')
    a = M.mth(t, 'MULTIPLY', M.mth(t, 'MULTIPLY', across, M.attr(t, 'sd', 'Fac')), br.outputs[0], clamp=True)
    em = M.nd(t, 'ShaderNodeEmission', {0: M.attr(t, 'Col', 'Color'), 1: 1.0})
    M.out(t, M.nd(t, 'ShaderNodeMixShader', {0: a, 1: M.nd(t, 'ShaderNodeBsdfTransparent'), 2: em}))
    try:
        m.cycles.emission_sampling = 'NONE'                                     # not a lamp: it mustn't change how the rest is sampled
    except Exception as ex:
        bl.log('steam: emission sampling left as it is', repr(ex))
    return m


def steam_wisps(base, t, r=.09, n=3, height=.55, seed=0, lean=(0.0, 0.0), dens=1.0, alpha=.30, rise=.30, turn=.6, evolve=.25, fade=(.45, 1.0, 1.6, 1.25), width=1.0):
    """The steam at time t (seconds) as arrays in the mug's own space, a pure function of its arguments: any picture can be made
    alone, in any order. n wisps from base (the tea's middle), each two ribbons crossed so it reads from any side. Waves climb
    them and the turbulence rises through them at `rise` (units a second) and slowly changes (evolve); the ribbons turn (turn,
    radians a second). dens = how much steam is left (1 full): as it drops the plume's top comes down, the wisps fade one after
    another (fade: how fast each goes) and break into gaps. width scales the ribbons. Returns [(V, Q, uv, attrs)], one per ribbon."""
    rng = np.random.default_rng(seed); out = []
    for i in range(n):
        a0 = rng.uniform(0, 2 * np.pi); rr = r * math.sqrt(rng.uniform(0, .45)); p0 = np.array(base, float) + (rr * math.cos(a0), rr * math.sin(a0), .002)
        hh = height * rng.uniform(.72, 1.08); ns = 48; s = np.linspace(0, 1, ns); ph = rng.uniform(0, 6.3, 3); amp = rng.uniform(.038, .068)
        f0, f1, wsc = rng.uniform(4, 7), rng.uniform(3.5, 6), rng.uniform(.8, 1.15); tws = rng.uniform(1.2, 3.0, 2)
        w0, w1 = rise * f0 / hh, rise * f1 / hh                                   # the waves' crests climb at `rise`
        C = np.stack([p0[0] + amp * np.sin(ph[0] + s * f0 - w0 * t) * s ** .8 + lean[0] * s ** 1.6,
                      p0[1] + amp * .9 * np.sin(ph[1] + s * f1 - w1 * t) * s ** .8 + lean[1] * s ** 1.6, p0[2] + hh * s], 1)
        wd = (.030 + .125 * s ** .8) * wsc * width
        x = np.clip(s / .16, 0, 1); top = .55 + .45 * dens                        # clear at the cup, thickest a little above, gone at the top
        sd = alpha * x * x * (3 - 2 * x) * np.clip(1 - s / top, 0, 1) ** 1.5 * float(np.clip(1 - (1 - dens) * fade[i % len(fade)], 0, 1))
        brk = (1 - dens) * (.6 + .4 * s)
        for c in range(2):
            tw = ph[2] + c * np.pi / 2 + s * tws[c] + turn * t; sv = np.stack([np.cos(tw), np.sin(tw), 0 * s], 1); nv = np.stack([-np.sin(tw), np.cos(tw), 0 * s], 1)
            nu = 7; V, uv = [], []
            for j in range(nu):
                f = j / (nu - 1) - .5; V.append(C + sv * (f * wd)[:, None] + nv * (.18 * wd * (f * f - .08))[:, None]); uv.append(np.stack([np.full(ns, j / (nu - 1)), s], 1))
            V = np.concatenate(V)
            Q = np.concatenate([np.stack([j * ns + np.arange(ns - 1), j * ns + np.arange(1, ns), (j + 1) * ns + np.arange(1, ns), (j + 1) * ns + np.arange(ns - 1)], 1) for j in range(nu - 1)])
            nco = V - np.array((0.0, 0.0, rise * t)) + np.array((seed * 1.37, seed * 2.11, 0.0))
            out.append((V, Q, np.concatenate(uv), dict(sd=np.tile(sd, nu), brk=np.tile(brk, nu), nw=np.full(len(V), seed * 3.1 + evolve * t), nco=nco)))
    return out


def steam_t(root, base, t, mat, light=None, name='steam_t', **k):
    """The steam at time t as objects under root (the mug), made by steam_wisps(base, t, **k). light(V) -> (N, 3): the light on
    those points (the mug's own space); without it a flat grey. Only the camera sees it: no shadows, reflections or light from it."""
    out = []
    for i, (V, Q, uv, at) in enumerate(steam_wisps(base, t, **k)):
        cols = light(V) if light is not None else np.full((len(V), 3), .3)
        o = bl.make_mesh(f'{name}{i}', V, Q, mat, cols=cols, uv=uv, attrs=dict(sd=at['sd'], brk=at['brk'], nw=at['nw']))
        a = o.data.attributes.new('nco', 'FLOAT_VECTOR', 'POINT'); a.data.foreach_set('vector', at['nco'].astype(np.float32).ravel())
        o.parent = root; o['steam'] = 1
        for v in ('diffuse', 'glossy', 'transmission', 'volume_scatter', 'shadow'):
            setattr(o, 'visible_' + v, False)
        out.append(o)
    return out


def lamp_light(pts, cam_loc, g=.35):
    """Each lamp's light at these points (world, (N, 3)), scattered toward cam_loc as droplets scatter it (Henyey-Greenstein, g):
    the sum of irradiance x phase, linear RGB (N, 3), and each lamp's mean share. A ray to each lamp makes the shadows (anything in
    the way but the lamp's own fitting). Lamps seen only in reflections are left out."""
    sc = bpy.context.scene; bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get()
    pts = np.asarray(pts, float); tot = np.zeros((len(pts), 3)); per = {}
    wo = np.asarray(cam_loc, float)[None] - pts; wo /= np.linalg.norm(wo, axis=1, keepdims=True)
    for o in sc.objects:
        if o.type != 'LIGHT' or o.hide_render or not o.visible_diffuse: continue
        L = o.data; Mw = o.matrix_world; Pl = np.array(Mw.translation); fwd = -np.array(Mw.to_3x3().col[2]); fwd /= np.linalg.norm(fwd); pw = np.array(L.color) * L.energy
        if L.type == 'SUN':
            wi = np.repeat(-fwd[None], len(pts), 0); dist = np.full(len(pts), 50.0); E = np.ones(len(pts))
        else:
            d = Pl[None] - pts; dist = np.linalg.norm(d, axis=1); wi = d / dist[:, None]; ca = (-wi) @ fwd
            if L.type == 'AREA': I = np.clip(ca, 0, None) / math.pi
            else:
                I = np.full(len(pts), 1 / (4 * math.pi))
                if L.type == 'SPOT':
                    c0 = math.cos(L.spot_size / 2); sm = max((1 - c0) * L.spot_blend, 1e-6); x = np.clip((ca - c0) / sm, 0, 1); I = I * x * x * (3 - 2 * x)
            E = I / dist ** 2
        vis = np.ones(len(pts))
        for j in np.nonzero(E > 1e-7)[0]:
            if sc.ray_cast(dg, Vector(pts[j]), Vector(wi[j]), distance=float(dist[j] - .06))[0]: vis[j] = 0.0
        cs = np.sum(-wi * wo, 1); ph = (1 - g * g) / (1 + g * g - 2 * g * cs) ** 1.5
        c = (E * vis * ph)[:, None] * pw[None]; tot += c; per[o.name] = [round(float(v), 4) for v in c.mean(0)]
    return tot, per


class LightGrid:
    """lamp_light on a grid round some steam (lo..hi, n points a side), sampled trilinearly: the lamps and the set don't move,
    the steam does. Build it before the steam exists (steam in the way would shade itself)."""
    def __init__(s, lo, hi, cam_loc, n=(8, 8, 12), g=.35):
        s.lo, s.hi, s.n = np.array(lo, float), np.array(hi, float), np.array(n)
        X = np.stack(np.meshgrid(*[np.linspace(s.lo[i], s.hi[i], s.n[i]) for i in range(3)], indexing='ij'), -1).reshape(-1, 3)
        v, s.per = lamp_light(X, cam_loc, g); s.G = v.reshape(*s.n, 3)

    def __call__(s, P_):
        u = np.clip((np.asarray(P_, float) - s.lo) / (s.hi - s.lo) * (s.n - 1), 0, s.n - 1 - 1e-6); i = np.floor(u).astype(int); f = u - i; out = 0
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                    out = out + w[:, None] * s.G[i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz]
        return out


def mug_steam(root, base, rr, seed, lean, t, dens, grid, mat, sb=1.5, amb=.05, alpha=.40, rise=.30, n=4, width=1.3, name='steam'):
    """P2's steam on one mug at time t: steam_t, lit by grid (a LightGrid) and a little ambient. Returns the objects."""
    Mw = np.array(root.matrix_world); ambc = np.array(bl.kelvin(3600))
    li = lambda V: .92 * (sb * grid(V @ Mw[:3, :3].T + Mw[:3, 3]) / math.pi + amb * ambc)
    return steam_t(root, base, t, mat, light=li, name=name, r=rr, seed=seed, lean=lean, dens=dens, alpha=alpha, rise=rise, n=n, width=width)


def seat_on(f, x, y, rf, sink=0.0):
    """How a mug's foot ring (radius rf) sits on a shape f (an SDF, stone below z ~ 1.2) at (x, y): the plane through the ground
    under the ring (the mug tips with a dish), raised until the ground pokes no more than `sink` through the foot (a dish isn't
    flat: elsewhere the foot clears it a little; 0 on flat stone, where a joint mustn't sink it). Returns (z, slope x, slope y, gap)."""
    a = np.linspace(0, 2 * np.pi, 64, endpoint=False); xy = np.stack([x + rf * np.cos(a), y + rf * np.sin(a)], 1)
    lo, hi = np.full(len(a), .30), np.full(len(a), 1.20)
    for _ in range(36):
        mid = (lo + hi) / 2; inside = f(np.concatenate([xy, mid[:, None]], 1)) < 0
        lo, hi = np.where(inside, mid, lo), np.where(inside, hi, mid)
    B = np.stack([np.ones_like(a), rf * np.cos(a), rf * np.sin(a)], 1); c = np.linalg.lstsq(B, hi, rcond=None)[0]; res = hi - B @ c
    o = res.max() - sink
    return float(c[0] + o), float(c[1]), float(c[2]), float(o - res.min())


def place_mug(root, x, y, z, sx, sy, yaw):
    """Stand a mug's root at (x, y, z), tipped to the ground's slope (sx, sy), turned yaw degrees."""
    n = Vector((-sx, -sy, 1.0)).normalized(); tilt = Vector((0, 0, 1)).rotation_difference(n).to_matrix().to_4x4()
    root.matrix_world = Matrix.Translation((x, y, z)) @ tilt @ Matrix.Rotation(R(yaw), 4, 'Z'); return root


# ------------------------------------------------------------------------------------------------ GROCK's biscuit (P3)
def shortbread(name='biscuit', r=.062, th=.020, seed=4):
    """A round shortbread biscuit lying on z = 0: a fluted edge, a ring of fork pricks, sugar on top, baked darker at the rim."""
    def f(P_):
        a = np.arctan2(P_[:, 1], P_[:, 0]); rr = r * (1 + .045 * np.cos(14 * a)); q = np.stack([np.hypot(P_[:, 0], P_[:, 1]) - rr + .006, np.abs(P_[:, 2] - th / 2) - th / 2 + .006], 1)
        d = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - .006
        for k in range(8):                                                     # fork pricks
            c = np.array([.55 * r * math.cos(k * math.pi / 4 + .2), .55 * r * math.sin(k * math.pi / 4 + .2), th + .001])
            d = np.maximum(d, -(np.linalg.norm(P_ - c, axis=1) - .0042))
        return d.astype(np.float32)
    m, t = M.new(name + '_m'); co = M.coord(t); sp = M.nd(t, 'ShaderNodeSeparateXYZ', {0: co})
    rad = M.mth(t, 'SQRT', M.mth(t, 'ADD', M.mth(t, 'MULTIPLY', sp.outputs[0], sp.outputs[0]), M.mth(t, 'MULTIPLY', sp.outputs[1], sp.outputs[1])))
    n = M.noise(t, co, 260, 3, .7); col = M.mixc(t, M.maprange(t, rad, .55 * r, 1.02 * r, smooth=True), srgb('#e2b66a'), srgb('#b77a35'))
    col = M.mixc(t, M.mth(t, 'MULTIPLY', M.maprange(t, n.outputs[0], .55, .75), .35), col, srgb('#f6ead2'))
    M.out(t, M.principled(t, color=col, rough=.62, spec=.30, sheen=.3, normal=M.bump(t, n, .35, .0015)))
    return bl.sculpt(name, f, (-r * 1.1, -r * 1.1, -.004), (r * 1.1, r * 1.1, th + .006), .0018, m)


# ------------------------------------------------------------------------------------------------ the vote's bulb signs (P3)
BULB_LETTERS = {                                                               # paths in a unit box (x right, y up); Y, O, U are theatre.letter's
    'G': [[(.5 + .5 * math.cos(a), .5 + .5 * math.sin(a)) for a in np.radians(np.linspace(38, 352, 34))] + [(1.0, .44), (.58, .44)]],
    'I': [[(.0, 0), (.0, 1)]], 'L': [[(0, 1), (0, 0), (.80, 0)]], 'T': [[(0, 1), (1, 1)], [(.5, 1), (.5, 0)]], 'N': [[(0, 0), (0, 1), (1, 0), (1, 1)]],
}
BULB_WIDTH = dict(G=.80, I=0.0, L=.60, T=.74, N=.74, U=.70, Y=.74, O=.80)     # a letter's width as a share of its height (condensed, like YOU)


def bulb_sign(lines, w, h, power=10.0, name='sign', paint='#1d2742', letters='#f0dfb4', seed=5, gap=.28):
    """A board in the YOU sign's style (theatre.you_sign): hand-cut, painted letters with a bulb every few millimetres. lines =
    [(text, cap height)]. Its bulbs share one emission material, name + '_bulb' (its strength lights or dims the sign). Faces -Y,
    as you_sign does. Returns (root, the bulb material)."""
    from d1 import theatre as T
    root = bl.empty(name); rng = np.random.default_rng(seed)
    Pb = np.array([(-w / 2, -h / 2), (w / 2, -h / 2 - .006), (w / 2 + .005, h / 2), (-w / 2 - .004, h / 2 + .005)])
    Lb = np.vstack([Pb[i] + (Pb[(i + 1) % 4] - Pb[i]) * f for i in range(4) for f in np.linspace(0, 1, 14, endpoint=False)]) + rng.normal(size=(56, 2)) * .0014
    o = bl.extrude_poly(name + '_board', Lb, .036, T.painted_wood(name + '_paint', srgb(paint), wear=.55, scale=3), .005, 3); o.parent = root
    e = M.emit(name + '_bulb', bl.kelvin(2700), power); ink = M.plain(name + '_ink', srgb(letters), .5, bump_s=.3, scale=3)
    caps = [c for _, c in lines]; z = (sum(caps) + gap * caps[0] * (len(lines) - 1)) / 2; lit = []
    for li, (txt, cap) in enumerate(lines):
        zc = z - cap / 2; z -= cap * (1 + gap)
        widths = [BULB_WIDTH.get(ch, .74) * cap if ch != ' ' else .45 * cap for ch in txt]
        sp = .22 * cap; tw = sum(widths) + sp * (len(txt) - 1); x = -tw / 2; rad = .0335 * cap / .23; spacing = .047 * cap / .23
        for k, ch in enumerate(txt):
            lw = widths[k]
            if ch != ' ':
                paths = BULB_LETTERS[ch] if ch in BULB_LETTERS else T.letter(ch); tiltz = np.radians(rng.normal() * 1.6)
                for path in paths:
                    pts = np.array([(x + px * lw, zc - cap / 2 + py * cap + .006 * cap / .23 * math.sin(k * 2.1)) for px, py in path]); c = np.array([x + lw / 2, zc])
                    pts = (pts - c) @ np.array([[math.cos(tiltz), math.sin(tiltz)], [-math.sin(tiltz), math.cos(tiltz)]]) + c
                    D = np.array([(a, -.0215, b) for a, b in pts]); ll = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(D, axis=0), axis=1))])
                    s = np.linspace(0, ll[-1], 40); Dm = np.stack([np.interp(s, ll, D[:, j]) for j in range(3)], 1) + rng.normal(size=(40, 3)) * [.0010, 0, .0010]
                    q = bl.tube_mesh(name + '_l', Dm, rad * (1 + .05 * np.sin(s * 40 / max(cap / .23, .3))), ink, seg=12, squash=.20); q.parent = root
                    nb = max(int(round(ll[-1] / spacing)), 1); closed = np.linalg.norm(D[0] - D[-1]) < 1e-6
                    lit += [np.array([np.interp(ll[-1] * j / nb, ll, D[:, q_]) for q_ in range(3)]) for j in range(nb if closed else nb + 1)]
            x += lw + sp
    done = []; cm = min(caps); br = .0165 * cm / .23 * 1.15; k_ = br / .0165; gap_b = .047 * cm / .23 * .55
    for q in lit:
        if any(np.linalg.norm(q - d) < gap_b for d in done): continue
        done.append(q); b = bl.lathe(name + '_b', [(.001, .030 * k_), (br * .6, .026 * k_), (br, .014 * k_), (br * .85, .002 * k_), (br * .55, -.004 * k_)][::-1], e, seg=16)
        b.parent = root; b.location = (q[0], q[1] - .005, q[2]); b.rotation_euler = (R(90), 0, 0)
    return root, e


# ------------------------------------------------------------------------------------------------ the banana
BANANA_R = [(0, .015), (.03, .019), (.08, .029), (.15, .042), (.30, .052), (.50, .0555), (.70, .053), (.85, .045), (.93, .034), (.97, .024), (.992, .013), (1.0, .0035)]


def loft(C, Rr, shape, na=72, caps=(True, True)):
    """Rings along the centre line C (n, 3) of radius Rr (n,), shaped by shape(angle) -> factor. Triangles, uv (around, along),
    the parameter t of each point along the line, its angle."""
    C = np.asarray(C, float); n = len(C); T_ = np.gradient(C, axis=0); T_ /= np.linalg.norm(T_, axis=1, keepdims=True)
    u = np.cross(T_[0], (0, 1.0, 0)); u = u if np.linalg.norm(u) > .1 else np.cross(T_[0], (1.0, 0, 0)); U = [unit(u)]
    for i in range(1, n): u = U[-1] - (U[-1] @ T_[i]) * T_[i]; U.append(unit(u))
    U = np.array(U); W = np.cross(T_, U); a = np.linspace(0, 2 * np.pi, na, endpoint=False); f = shape(a)
    V = (C[:, None] + Rr[:, None, None] * f[None, :, None] * (np.cos(a)[None, :, None] * U[:, None] + np.sin(a)[None, :, None] * W[:, None])).reshape(-1, 3)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]); tt = np.repeat(L / L[-1], na); aa = np.tile(a, n)
    uv = np.stack([aa * float(np.mean(Rr)), np.repeat(L, na)], 1); j = np.arange(na); k = (j + 1) % na
    Q = tris(np.concatenate([np.stack([i * na + j, i * na + k, (i + 1) * na + k, (i + 1) * na + j], 1) for i in range(n - 1)]))
    extra, et = [], []
    for end, on in ((0, caps[0]), (n - 1, caps[1])):
        if not on: continue
        c = len(V) + len(extra); extra.append(C[end]); et.append(0.0 if end == 0 else 1.0); s = end * na
        Q = np.vstack([Q, np.stack([np.full(na, c), s + k, s + j], 1) if end == 0 else np.stack([np.full(na, c), s + j, s + k], 1)])
    if extra:
        V = np.vstack([V, np.array(extra)]); uv = np.vstack([uv, np.zeros((len(extra), 2))]); tt = np.concatenate([tt, et]); aa = np.concatenate([aa, np.zeros(len(extra))])
    return V, Q, uv, tt, aa


def pent(n=5, g=.5, a0=0.0):
    k = 2 * np.pi / n
    return lambda a: (np.cos(np.pi / n) / np.cos(np.mod(a - a0, k) - np.pi / n)) ** g


def banana_geo(chord=.56, bow=.088, seed=3):
    """The fruit (local: along X, the stalk at -X, its back bowed up +Z) and its stalk. Returns [(V, T, uv, cols), ...]."""
    t = np.linspace(0, 1, 150); C = np.stack([(t - .5) * chord, 0 * t, bow * (1 - (2 * t - 1) ** 2)], 1)
    Rr = np.interp(t, *zip(*BANANA_R)); V, Q, uv, tt, aa = loft(C, Rr, pent(5, .95), 80)
    yel, grn, brn, tip = (np.array(srgb(c)) for c in ('#f2b414', '#8c972c', '#6b4a1c', '#1e1208'))
    n = S.fbm((V * 9).astype(np.float32), 3, seed); col = yel * (1 + .07 * n[:, None])
    col = col + (grn - col) * (np.clip((.15 - tt) / .15, 0, 1) ** 1.1 * .85)[:, None]
    ridge = np.clip((np.cos(5 * aa) - .86) / .14, 0, 1) * (.35 + .65 * np.clip(np.maximum(.20 - tt, tt - .78) / .18, 0, 1)); col = col + (brn - col) * (ridge * .55)[:, None]
    col = col + (brn - col) * (np.clip((tt - .885) / .045, 0, 1) * .55)[:, None]            # the blossom end browns, then goes dark
    col = col + (tip - col) * np.clip((tt - .935) / .040, 0, 1)[:, None]
    out = [(V, Q, uv, np.clip(col, 0, 1))]
    T0 = unit(C[1] - C[0]); s = np.linspace(0, 1, 30); Cs = C[0][None] - T0[None] * (.085 * s)[:, None] + np.array([0, 0, 1.0])[None] * (.016 * s ** 2)[:, None]
    Rs = .0160 - .0012 * s; Rs[-1] *= .97; Vs, Qs, uvs, ts, as_ = loft(Cs, Rs, pent(4, .7, .4), 40, caps=(False, True))
    g0, b0, d0 = (np.array(srgb(c)) for c in ('#5d5a24', '#6b4a22', '#2c1a0b'))          # the stalk: green at the fruit, brown, a dark cut tip
    f = np.clip((ts - .25) / .55, 0, 1)[:, None]; cs = g0 * (1 - f) + b0 * f; cs = cs + (d0 - cs) * np.clip((ts - .82) / .14, 0, 1)[:, None]
    cs = cs * (1 + .10 * S.fbm((Vs * 30).astype(np.float32), 2, seed + 1))[:, None]; cs[-1] = d0
    out.append((Vs, Qs, uvs, np.clip(cs, 0, 1)))
    return out


def banana(pm, name='banana', seed=3):
    """The banana, its middle at the origin, along X (the stalk at -X), its back up."""
    root = bl.empty(name)
    for i, (V, Q, uv, col) in enumerate(banana_geo(seed=seed)):
        o = bl.make_mesh(name + ('_skin', '_stalk')[i], V, Q, pm['banana'] if i == 0 else (pm.get('stalk') or pm['banana']), cols=col, uv=uv); o.parent = root
    return root


# ------------------------------------------------------------------------------------------------ EXHIBIT A
def splat_height(V, w, hh, nx, ny):
    """The highest point of V over each cell of a w x hh grid centred on the origin."""
    hm = np.zeros((nx, ny)); ix = np.clip(((V[:, 0] + w / 2) / w * (nx - 1)).round().astype(int), 0, nx - 1); iy = np.clip(((V[:, 1] + hh / 2) / hh * (ny - 1)).round().astype(int), 0, ny - 1)
    np.maximum.at(hm, (ix, iy), V[:, 2]); return hm


def dilate(a, r):
    out = a.copy()
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r: out = np.maximum(out, np.roll(np.roll(a, dx, 0), dy, 1))
    return out


def bag_print(w, hh, px=420):
    """What is printed on the bag: a red band with EVIDENCE, a white panel with lines to write on, a ring round the tie hole."""
    from PIL import Image, ImageDraw, ImageFont
    W, Hh = int(w * px * 2.4), int(hh * px * 2.4); k = W / w
    rgb = Image.new('RGB', (W, Hh), (255, 255, 255)); al = Image.new('L', (W, Hh), 0); d = ImageDraw.Draw(rgb); da = ImageDraw.Draw(al)
    P = lambda x, y: (int((x + w / 2) * k), int((hh / 2 - y) * k))
    x0, x1, yt = -w / 2 + .045, w / 2 - .045, hh / 2 - .085
    d.rectangle((*P(x0, yt), *P(x1, yt - .062)), fill=(178, 28, 30)); da.rectangle((*P(x0, yt), *P(x1, yt - .062)), fill=255)
    f = ImageFont.truetype(FONT, int(.050 * k)); d.text(P(0, yt - .031), 'EVIDENCE', fill=(250, 246, 238), font=f, anchor='mm')
    d.rectangle((*P(x0, yt - .062), *P(x1, yt - .20)), fill=(246, 244, 238)); da.rectangle((*P(x0, yt - .062), *P(x1, yt - .20)), fill=235)
    for i in range(4):
        y = yt - .090 - i * .030; d.line((*P(x0 + .02, y), *P(x1 - .02, y)), fill=(70, 70, 76), width=max(2, int(.0028 * k)))
    c = P(-w / 2 + .030, hh / 2 - .030); r = int(.014 * k); da.ellipse((c[0] - r, c[1] - r, c[0] + r, c[1] + r), fill=255); d.ellipse((c[0] - r, c[1] - r, c[0] + r, c[1] + r), fill=(240, 240, 236)); r2 = int(.0075 * k); da.ellipse((c[0] - r2, c[1] - r2, c[0] + r2, c[1] + r2), fill=0)
    return lin(rgb), np.asarray(al, np.float32) / 255


def plastic_mat(name, img=None):
    """Thin clear plastic, crumpled: mostly see-through, glinting where it turns away; the printing on it is opaque."""
    m, t = M.new(name); co = M.coord(t)
    crk = M.nd(t, 'ShaderNodeTexVoronoi', {'Vector': co, 'Scale': 16.0}, feature='DISTANCE_TO_EDGE')
    hgt = M.mth(t, 'ADD', M.maprange(t, crk.outputs['Distance'], 0, .10), M.mth(t, 'MULTIPLY', M.noise(t, co, 38, 3, .6).outputs[0], .6))
    b = M.bump(t, hgt, .22, .003)
    lw = M.nd(t, 'ShaderNodeLayerWeight', {'Blend': .30, 'Normal': b}); fr = M.mth(t, 'ADD', M.mth(t, 'MULTIPLY', lw.outputs['Fresnel'], .85), .05, clamp=True)
    gl = M.nd(t, 'ShaderNodeBsdfGlossy', {'Color': (1, 1, 1, 1), 'Roughness': .07, 'Normal': b}); tr = M.nd(t, 'ShaderNodeBsdfTransparent', {'Color': (.965, .965, .955, 1)})
    film = M.nd(t, 'ShaderNodeMixShader', {0: fr, 1: tr, 2: gl}); hz = M.nd(t, 'ShaderNodeBsdfDiffuse', {'Color': (.9, .9, .9, 1)}); film = M.nd(t, 'ShaderNodeMixShader', {0: .035, 1: film, 2: hz})
    if img is not None:
        ti = M.nd(t, 'ShaderNodeTexImage', {0: M.attr(t, 'uv2', 'Vector')}); ti.image = img; ti.extension = 'CLIP'; ti.interpolation = 'Cubic'
        ink = M.principled(t, color=ti.outputs['Color'], rough=.5, spec=.4, normal=b); film = M.nd(t, 'ShaderNodeMixShader', {0: ti.outputs['Alpha'], 1: film, 2: ink})
    M.out(t, film); return m


def tag_tex(text, w, h, px=2600):
    from PIL import Image, ImageDraw, ImageFont
    W, Hh = int(w * px), int(h * px); k = W / w; rng = np.random.default_rng(4)
    a = (np.asarray(Image.fromarray((rng.random((Hh // 8 + 1, W // 8 + 1)) * 255).astype(np.uint8)).resize((W, Hh), Image.BICUBIC), np.float32) / 255 - .5) * 26
    base = np.clip(np.array([214, 178, 118], np.float32)[None, None] + a[..., None], 0, 255); im = Image.fromarray(base.astype(np.uint8)); d = ImageDraw.Draw(im)
    P = lambda x, y: (int((x + w / 2) * k), int((h / 2 - y) * k)); hc = P(-w / 2 + .042, 0)
    r = int(.024 * k); d.ellipse((hc[0] - r, hc[1] - r, hc[0] + r, hc[1] + r), fill=(226, 196, 140), outline=(150, 118, 70), width=max(2, int(.0018 * k)))
    d.rectangle((*P(-w / 2 + .075, h / 2 - .012), *P(w / 2 - .012, -h / 2 + .012)), outline=(120, 80, 50), width=max(2, int(.0016 * k)))
    tx0, tx1 = -w / 2 + .085, w / 2 - .022; size = 120; f = ImageFont.truetype(FONT, size)
    size = int(size * min((tx1 - tx0) * k / f.getlength(text), .60 * h * k / (size * .72))); f = ImageFont.truetype(FONT, size)
    d.text(P((tx0 + tx1) / 2, .012), text, fill=(30, 20, 16), font=f, anchor='mm')
    for i in range(2):
        y = -h / 2 + .030 + i * .022; d.line((*P(tx0 + .01, y), *P(tx1 - .01, y)), fill=(140, 104, 66), width=max(2, int(.0014 * k)))
    return lin(im)


def tag(pm, text='EXHIBIT A', w=.30, h=.15, name='tag'):
    """A manila luggage tag lying flat (+Z up), its hole end cut on the slant, a reinforcing ring, the words in big letters.
    Returns (object, where the hole is)."""
    c = .036; P = np.array([(-w / 2 + c, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2 + c, h / 2), (-w / 2, h / 2 - c), (-w / 2, -h / 2 + c)])
    hc = (-w / 2 + .042, 0.0); hole = np.array([(hc[0] + .0105 * math.cos(a), .0105 * math.sin(a)) for a in np.linspace(0, 2 * np.pi, 24, endpoint=False)])
    img = M.image_np(name + '_t', tag_tex(text, w, h)); m, t = M.new(name + '_m'); co = M.coord(t); sp = M.nd(t, 'ShaderNodeSeparateXYZ', {0: co})
    uv = M.nd(t, 'ShaderNodeCombineXYZ', {0: M.maprange(t, sp.outputs[0], -w / 2, w / 2), 1: M.maprange(t, sp.outputs[1], -h / 2, h / 2)})
    ti = M.nd(t, 'ShaderNodeTexImage', {0: uv}); ti.image = img; ti.extension = 'EXTEND'; ti.interpolation = 'Cubic'
    M.out(t, M.principled(t, color=ti.outputs[0], rough=.82, spec=.25, sheen=.2, normal=M.bump(t, M.noise(t, co, 90, 4, .7), .12, .002)))
    o = bl.extrude_poly(name, P, .0045, m, .0012, 2, holes=(hole,)); o.rotation_euler = (0, 0, 0)
    rg = bl.tube_mesh(name + '_ring', [(hc[0] + .016 * math.cos(a), .016 * math.sin(a), .0026) for a in np.linspace(0, 2 * np.pi, 40, endpoint=False)], .0035, m, seg=8, closed=True, squash=.35); rg.parent = o
    return o, hc


def evidence(pm, name='evidence', w=.46, hh=.80, seed=5, ban_at=(.0, -.05), ban_yaw=-58, stand=78.0, tag_at=(-.13, -.265, 9.0)):
    """The banana sealed in a clear evidence bag, a big manila tag (EXHIBIT A) tied to its top corner, lying on it. Built flat
    (z up, the bag's top toward +Y); stand > 0 stands it up leaning back (degrees up from the floor), its foot on z = 0."""
    root = bl.empty(name); fb = bl.empty(name + '_flat'); fb.parent = root; nx, ny = 110, 190
    Mb = np.array(Matrix.Translation((ban_at[0], ban_at[1], 0)) @ Matrix.Rotation(R(ban_yaw), 4, 'Z') @ Matrix.Rotation(R(90), 4, 'X'))
    parts = banana_geo(seed=3); Vall = np.vstack([p[0] for p in parts]); Vw = Vall @ Mb[:3, :3].T + Mb[:3, 3]; lift = .004 - Vw[:, 2].min()
    bn = banana(pm, name + '_banana'); bn.matrix_world = Matrix.Translation((0, 0, lift)) @ Matrix(Mb.tolist()); bn.parent = fb
    Vw[:, 2] += lift; hm = splat_height(Vw, w, hh, nx, ny); hm = dilate(hm, 2); bh = _blur1(_blur1(hm, 3.0, 0), 3.0, 1); drape = np.maximum(hm, bh * 1.04)
    x = np.linspace(-w / 2, w / 2, nx); y = np.linspace(-hh / 2, hh / 2, ny); X, Y = np.meshgrid(x, y, indexing='ij'); e = np.minimum(w / 2 - np.abs(X), hh / 2 - np.abs(Y))
    rise = np.clip((e - .020) / .055, 0, 1); rise = rise * rise * (3 - 2 * rise)
    P2 = np.stack([X * 30, Y * 30, np.full_like(X, seed * 1.0)], -1).reshape(-1, 3).astype(np.float32); cr = S.fbm(P2, 3, seed).reshape(X.shape)
    fold = sum(np.exp(-((np.cos(a) * X + np.sin(a) * Y - o_) / .012) ** 2) for a, o_ in ((.5, .05), (2.1, -.12), (1.2, .22), (2.7, .18))) * .004
    Z = .0022 + rise * (np.maximum(.012, drape + .006) + .0022 * cr - fold)
    V = np.stack([X, Y, Z], -1).reshape(-1, 3); i = (np.arange(nx - 1)[:, None] * ny + np.arange(ny - 1)[None]).ravel()
    uv = np.stack([(X / w + .5).ravel(), (Y / hh + .5).ravel()], 1)
    rgb, al = bag_print(w, hh); img = image_rgba(name + '_print', rgb, al)
    o = bl.make_mesh(name + '_bag', V, np.stack([i, i + ny, i + ny + 1, i + 1], 1), plastic_mat(name + '_plastic', img), uv=uv); o.parent = fb
    yz = hh / 2 - .048; zz = .0022 + np.interp(yz, y, Z[nx // 2]) + .002
    for dy in (-.008, .008):
        q = bl.tube_mesh(name + '_zip', [(-w / 2 + .012, yz + dy, zz), (0, yz + dy, zz + .001), (w / 2 - .012, yz + dy, zz)], .0042, plastic_mat(name + '_zipm'), seg=10); q.parent = fb
    tw, th_ = .32, .16; near = (np.abs(X - tag_at[0]) < tw * .6) & (np.abs(Y - tag_at[1]) < tw * .6); zt = float(Z[near].max() if near.any() else .01) + .004
    tg, hc = tag(pm, name=name + '_tag', w=tw, h=th_); tg.location = (tag_at[0], tag_at[1], zt); tg.rotation_euler = (0, 0, R(tag_at[2])); tg.parent = fb
    hw = np.array(tg.matrix_basis @ Vector((hc[0], hc[1], .004)))[:3]; corner = np.array([-w / 2 + .030, hh / 2 - .030, .006])
    path = [tuple(hw), tuple(hw + [-.035, .05, .006]), (-w / 2 - .045, hw[1] + .22, .012), (-w / 2 - .040, hh / 2 - .16, .010), tuple(corner + [-.03, -.035, .006]), tuple(corner)]
    q = bl.tube_mesh(name + '_string', S.catmull(path, 12), .0042, pm['twine'], seg=8); q.parent = fb
    kn = bl.sculpt(name + '_knot', S.union(S.sphere(tuple(hw + [0, 0, .004]), .010), S.sphere(tuple(hw + [.008, .004, .006]), .008), k=.006), tuple(hw - .03), tuple(hw + .03), .0018, pm['twine']); kn.parent = fb
    if stand: fb.rotation_euler = (R(stand), 0, 0); fb.location = (0, 0, hh / 2 * math.sin(R(stand)) + .004)
    return root


# ------------------------------------------------------------------------------------------------ the handbag
def handbag_geo(ab=.365, bb=.185, nb=2.6, at=.340, zh=.40, H=.260, phi=70, nt=160, nz=50, bulge=.040, th=.013):
    """A frame bag, its frame open: rings from the flat bottom (a rounded oblong) up to the mouth, which the two halves of
    the arched frame make as they swing open about the hinge line. Outer leather, inner lining, the rim between."""
    t = np.linspace(0, 2 * np.pi, nt, endpoint=False); ct, st = np.cos(t), np.sin(t)
    sp, cp = math.sin(R(phi)), math.cos(R(phi))
    Mo = np.stack([at * ct, H * sp * st * np.abs(st), zh + H * cp * st ** 2], 1)
    B = np.stack([ab * np.sign(ct) * np.abs(ct) ** (2 / nb), bb * np.sign(st) * np.abs(st) ** (2 / nb), 0 * t], 1)
    tau = np.linspace(0, 1, nz) ** 1.15; rings = []
    for k, ta in enumerate(tau):
        P = B * (1 - ta) + Mo * ta; d = np.roll(P, -1, 0) - np.roll(P, 1, 0); nrm = np.stack([d[:, 1], -d[:, 0], 0 * t], 1); nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
        P = P + nrm * (bulge * math.sin(math.pi * ta ** .8) ** .9 * (.35 + .65 * np.abs(st)))[:, None]      # the belly sits low: it sags
        if ta < .12: P[:, :2] *= 1 - .14 * (1 - ta / .12) ** 2
        rings.append(P)
    O = np.array(rings); I = O.copy()
    for k in range(nz):
        d = np.roll(O[k], -1, 0) - np.roll(O[k], 1, 0); nrm = np.stack([d[:, 1], -d[:, 0], 0 * t], 1); nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9); I[k] = O[k] - nrm * th
    I[0, :, 2] = th; I[1, :, 2] = np.maximum(I[1, :, 2], th * 1.6)
    no = nz * nt; V = np.vstack([O.reshape(-1, 3), I.reshape(-1, 3), [[0, 0, 0], [0, 0, th]]]); j = np.arange(nt); k_ = (j + 1) % nt; Qs, mid = [], []
    for k in range(nz - 1):
        Qs.append(tris(np.stack([k * nt + j, k * nt + k_, (k + 1) * nt + k_, (k + 1) * nt + j], 1))); mid.append(np.zeros(2 * nt, int))
        Qs.append(tris(np.stack([no + k * nt + j, no + (k + 1) * nt + j, no + (k + 1) * nt + k_, no + k * nt + k_], 1))); mid.append(np.ones(2 * nt, int))
    top = (nz - 1) * nt; Qs.append(tris(np.stack([top + j, top + k_, no + top + k_, no + top + j], 1))); mid.append(np.zeros(2 * nt, int))
    c0, c1 = 2 * no, 2 * no + 1; Qs.append(np.stack([np.full(nt, c0), k_, j], 1)); mid.append(np.zeros(nt, int)); Qs.append(np.stack([np.full(nt, c1), no + j, no + k_], 1)); mid.append(np.ones(nt, int))
    return V, np.concatenate(Qs), np.concatenate(mid), Mo, dict(at=at, zh=zh, H=H, phi=phi, O=O, t=t)


def handbag(pm, name='handbag', mugs=True, seed=7, chip_front=True):
    """Her big old handbag standing on z = 0, front toward -Y, its frame open, the two mugs poking out (their handles out to
    the sides, the chipped one on the right as we look)."""
    root = bl.empty(name); V, T_, mid, Mo, g = handbag_geo()
    o = bl.make_mesh(name + '_body', V, T_, [pm['leather'], pm['lining']], midx=mid); o.parent = root
    at, zh, H, phi = g['at'], g['zh'], g['H'], g['phi']; sp, cp = math.sin(R(phi)), math.cos(R(phi))
    for s in (-1, 1):                                                         # the two halves of the frame, the hinges, the clasp
        tt = np.linspace(0, np.pi, 70); ct, st = np.cos(tt), np.sin(tt)
        bar = np.stack([at * ct, s * H * sp * st ** 2 + s * .008, zh + H * cp * st ** 2 + .013], 1); q = bl.tube_mesh(name + '_frame', bar, .017, pm['brass'], seg=14); q.parent = root
        q = bl.tube_mesh(name + '_hinge', [(s * at, -.028, zh + .010), (s * at, 0, zh + .012), (s * at, .028, zh + .010)], .021, pm['brass'], seg=16); q.parent = root
        c = np.array([0, s * (H * sp + .008), zh + H * cp + .013]); tip = c + [0, -s * .022, .036]
        q = bl.tube_mesh(name + '_stem', [tuple(c), tuple((c + tip) / 2), tuple(tip)], .0085, pm['brass'], seg=10); q.parent = root
        q = bl.sculpt(name + '_ball', S.sphere(tuple(tip + [0, -s * .004, .016]), .029), tuple(tip - .05), tuple(tip + .06), .003, pm['brass_b']); q.parent = root
    hp = [(-at - .004, 0, zh + .010), (-at * .86, 0, zh + .20), (-at * .52, 0, zh + .37), (0, 0, zh + .43), (at * .52, 0, zh + .37), (at * .86, 0, zh + .20), (at + .004, 0, zh + .010)]
    q = bl.tube_mesh(name + '_handle', S.catmull(hp, 12), .019, pm['leather'], seg=16); q.parent = root
    for s in (-1, 1):
        a = np.array(S.catmull(hp, 12)[3 if s < 0 else -4]); q = bl.tube_mesh(name + '_loop', [tuple(a + .027 * np.array([math.cos(u), math.sin(u), 0])) for u in np.linspace(0, 2 * np.pi, 24, endpoint=False)], .0055, pm['brass'], seg=8, closed=True); q.parent = root
    O, tt = g['O'], g['t']
    for tc in (R(42), R(138), R(222), R(318)):                               # the welts where the front and back meet the gussets
        j = int(np.argmin(np.abs(np.angle(np.exp(1j * (tt - tc)))))); pts = O[2:-1, j]; d = pts.copy(); d[:, 2] = 0; d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        q = bl.tube_mesh(name + '_welt', pts + d * .004, .0075, pm['leather'], seg=10); q.parent = root
    rb = O[3].copy(); d = rb.copy(); d[:, 2] = 0; d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    q = bl.tube_mesh(name + '_welt', rb + d * .004, .0080, pm['leather'], seg=10, closed=True); q.parent = root
    for x_, y_ in ((-.27, -.10), (.27, -.10), (-.27, .10), (.27, .10)):
        q = bl.lathe(name + '_foot', [(.001, -.004), (.018, -.004), (.020, .004), (.001, .010)], pm['brass'], seg=20, loc=(x_, y_, 0)); q.parent = root
    if mugs:
        for i, ch in enumerate((False, True)):
            mg = mug(pm, name + ('_mug_a', '_mug_b')[i], **(HERS if ch and chip_front else HIS), seed=seed + i)
            mg.matrix_world = Matrix(MUG_IN_BAG[i].tolist()); mg.parent = root
    return root


def mug_in_bag(x, z, yaw, lean, fwd):
    """Where a mug sits in the bag: its base at (x, 0, z), turned yaw, leaning out sideways and toward the front (degrees)."""
    return np.array(Matrix.Translation((x, .012, z)) @ Matrix.Rotation(R(fwd), 4, 'X') @ Matrix.Rotation(R(lean), 4, 'Y') @ Matrix.Rotation(R(yaw), 4, 'Z'))


MUG_IN_BAG = [mug_in_bag(-.163, .362, 180, -16, 9), mug_in_bag(.160, .372, 0, 16, 9)]   # a V, handles out over the hinges, rims tipped to the front (was lean -6/6, fwd 3)
HIS = dict(r=.150, h=.300)                                                    # the pair: his a touch taller and unmarked;
HERS = dict(r=.146, h=.272, chipped=True, dent=1.0, scuff=(-60, .40, .085, .030))   # hers shorter, chipped, dented, scuffed


# ------------------------------------------------------------------------------------------------ the teller's gloves
class GloveStyle(H.Style):
    """Cotton gloves on a grown-up's hands: fat soft fingers that hardly taper, no nails, no knuckles to speak of."""
    length = {'index': (.44, .29, .24), 'middle': (.49, .32, .25), 'ring': (.44, .30, .24), 'little': (.34, .23, .20)}
    radius = {'index': (.160, .156, .150, .142), 'middle': (.164, .160, .154, .145), 'ring': (.158, .154, .148, .140), 'little': (.142, .138, .132, .126)}
    thumb_rad = (.218, .188, .175, .155)
    wrist = (.280, .30, -.62, .80)
    plump = 1.12; nails = False; knuckle = .22; flesh = .30; lines = False; cushion = True


SPREAD = dict(index=(-16, 0, 4, 2), middle=(-3, -3, 3, 2), ring=(10, 0, 5, 3), little=(24, 3, 8, 5), thumb=(70, 10, 4, 2, (.75, .4, -.5)))
CUP = dict(index=(-5, 20, 26, 14), middle=(-1, 24, 30, 16), ring=(3, 28, 34, 18), little=(8, 30, 36, 20), thumb=(52, 28, 14, 16, (.75, .35, -.55)))
SOFT = dict(index=(-6, 10, 16, 9), middle=(-1, 12, 18, 10), ring=(4, 15, 20, 11), little=(10, 17, 22, 12), thumb=(54, 22, 10, 10, (.75, .38, -.52)))
FLAT = dict(index=(-8, 6, 6, 3), middle=(-2, 4, 6, 3), ring=(5, 6, 8, 4), little=(13, 8, 10, 5), thumb=(56, 16, 6, 4, (.75, .4, -.5)))
LIFT = dict(index=(-9, -14, 4, 2), middle=(-2, -16, 3, 2), ring=(6, -14, 4, 2), little=(15, -12, 5, 3), thumb=(58, 6, 4, 2, (.75, .4, -.5)))
POINT = dict(H.P_POINT, index=(-3, 2, 6, 4))
GLOVE_PC = (0, .06, 0)                                                      # the palm's middle, in the hand's own units


def glove_sdf(pose):
    hd = H.Hand(pose, GloveStyle()); f = hd.f
    ax = S.frame((0, 1.0, 0))
    cuff = S.union(S.scale3(S.cone((0, -.48, 0), (0, -.87, 0), .296, .364), (1, 1, .84)), S.scale3(S.torus((0, -.855, 0), .354, .031, ax), (1, 1, .84)), k=.02)
    f = S.union(f, cuff, k=.06)
    back = []                                                               # the three stitched lines on the back
    for x in (-.245, -.005, .238):
        ys = np.linspace(.30, -.24, 14); P = np.stack([np.full(14, x), ys, np.full(14, .75)], 1).astype(np.float32)
        for _ in range(50): P[:, 2] -= np.clip(f(P), -.05, .2) * .85
        back.append(S.tube(P - [0, 0, .004], .0105))
    f = S.sub(f, S.union(*back), k=.012)
    f = S.sub(f, S.scale3(S.cone((0, -.58, 0), (0, -1.05, 0), .248, .332), (1, 1, .80)), k=.015)
    return hd, f


GLOVE_POSES = dict(spread=SPREAD, cup=CUP, soft=SOFT, flat=FLAT, lift=LIFT, point=POINT)
_GLOVES = {}                                                                # meshes already sculpted, kept across scene resets


def glove(pm, pose='spread', name='glove', h=.010, fuzz=4000, seed=0):
    """One glove in the hand's own units (a right hand; mirror it for the left). pose: a name in GLOVE_POSES."""
    key = (pose, h, seed)
    if key not in _GLOVES:
        hd, f = glove_sdf(GLOVE_POSES[pose]); base = np.array([.80, .79, .76])

        def paint(P, N):
            tips, kn, _ = hd.paint_masks(P); c = np.tile(base, (len(P), 1)) * (1 + .03 * S.fbm(P * 3, 2, seed))[:, None]
            return np.clip(c * (1 - .16 * tips - .06 * kn)[:, None], 0, 1)
        disp = lambda P, N: S.fbm(P * 5, 3, seed + 2) * .010 + S.fbm(P * 16, 2, seed + 5) * .003
        o, V, Q, N, cols = bl.sculpt(name, f, (-1.40, -1.05, -1.05), (1.15, 1.95, .80), h, pm['glove'], disp=disp, paint=paint, keep=True)
        _GLOVES[key] = (V, Q, cols)
    else:
        V, Q, cols = _GLOVES[key]; o = bl.make_mesh(name, V, Q, pm['glove'], cols=cols)
    if fuzz: bl.fuzz(name + '_fz', V, Q, fuzz, .030, .0016, pm['glove_fz'], seed=seed + 3, lift=.45, curl=.8, parent=o)
    return o


def place_glove(o, pos, fingers, back, hs=.40, left=False, roll=0.0):
    """Put a glove's palm at pos, its fingers pointing along fingers, the back of the hand toward back. roll turns it about the
    line of sight (degrees), for a wobble."""
    Y = unit(fingers); Z = unit(np.asarray(back, float) - (np.asarray(back, float) @ Y) * Y); X = np.cross(Y, Z)
    Rm = np.stack([X, Y, Z], 1)
    if roll: Rm = S.rot((0, 1, 0), roll) @ Rm
    Mx = Matrix.Translation([float(v) for v in pos]) @ Matrix(Rm.tolist()).to_4x4() @ Matrix.Scale(hs, 4)
    if left: Mx = Mx @ Matrix.Diagonal((-1, 1, 1, 1))
    o.matrix_world = Mx @ Matrix.Translation([-v for v in GLOVE_PC]); return o


TELLER = {                                                                    # per glove: (left, fingers, where, fingers dir, back dir, roll)
    # where: an offset from the middle of the sill, or ('tip', dz): the index fingertip dz above the bell's plunger
    'up': [(False, 'spread', (-.44, -.10, .64), (-.30, -.12, 1), (0, 1, 0), 0), (True, 'spread', (.44, -.10, .64), (.30, -.12, 1), (0, 1, 0), 0)],
    'giggle': [(False, 'soft', (-.05, -.20, .74), (.58, -.06, .81), (0, -1, 0), 8), (True, 'soft', (.09, -.27, .62), (-.55, -.06, .83), (0, -1, 0), -6)],
    'ring': [(False, 'spread', (-.42, -.10, .62), (-.30, -.12, 1), (0, 1, 0), 0), (True, 'point', ('tip', -.004), (.10, -.80, -.59), (0, -.59, .80), 0)],
    'hover': [(False, 'spread', (-.42, -.10, .62), (-.30, -.12, 1), (0, 1, 0), 0), (True, 'point', ('tip', .16), (.10, -.80, -.59), (0, -.59, .80), 0)],
}


def clasp(c=(-.10, -.18, .58), yaw=52.0, tilt=31.0, d=.066, pose='soft'):
    """Two gloves palm to palm (delight: a little clap held), turned yaw so the near glove's back is to us, tilted."""
    Rz, Ry = S.rot((0, 0, 1), yaw), S.rot((0, 1, 0), tilt); n = Ry @ (Rz @ np.array([1.0, 0, 0])); F = Ry @ np.array([0, -.10, 1.0]); c = np.array(c)
    return [(False, pose, tuple(c - n * d), tuple(F), tuple(-n), 0), (True, pose, tuple(c + n * d), tuple(F), tuple(n), 0)]


TELLER['giggle'] = clasp()
TELLER['lift'] = [TELLER['ring'][0], TELLER['ring'][1][:2] + (('tip', .05),) + TELLER['ring'][1][3:]]     # P5: the bell rung, the finger just up
TELLER['reach'] = [TELLER['hover'][0], TELLER['hover'][1][:2] + (('tip', .34),) + TELLER['hover'][1][3:]]  # P5: on its way down to the bell


def index_tip(pose):
    """The tip of the glove's index finger, in the hand's own units."""
    hd = H.Hand(GLOVE_POSES[pose], GloveStyle()); j = [np.array(q) for q in hd.j['index']]
    return j[3] + unit(j[3] - j[2]) * GloveStyle.radius['index'][3] * .92


def teller(pm, pose, at, bell_top, hs=.37, fuzz=4000, seed=11, sleeves=False):
    """The teller: two white gloves and nobody in them, at the window. at = the middle of the window's sill at the card's
    front face; bell_top = the top of the bell's plunger. sleeves: a white shirt cuff and a dark sleeve on each, back through the
    window and down out of sight (as frame 0's gloves_b draws them)."""
    out = []
    if sleeves:
        slv = pm.get('sleeve') or M.felt('t_sleeve', srgb('#1f2538'), scale=4, sheen=.3); cuf = pm.get('cuff') or M.plain('t_cuff', srgb('#f2eee6'), .55, sheen=.2)
    for i, (left, fp, off, fd, bk, roll) in enumerate(TELLER[pose]):
        o = glove(pm, fp, 'glove_%s_%d' % (pose, i), fuzz=fuzz, seed=seed)
        if isinstance(off, tuple) and off and off[0] == 'tip':
            Y = unit(fd); Z = unit(np.asarray(bk, float) - (np.asarray(bk, float) @ Y) * Y); Rm = np.stack([np.cross(Y, Z), Y, Z], 1)
            tl = index_tip(fp) * ([-1, 1, 1] if left else 1) - np.array(GLOVE_PC); pos = np.array(bell_top) + [0, 0, off[1]] - Rm @ (tl * hs)
        else: pos = np.array(at, float) + off
        place_glove(o, pos, fd, bk, hs, left, roll); out.append(o)
        if sleeves:
            Y = unit(fd) if not roll else S.rot((0, 1, 0), roll) @ unit(fd); c0 = np.asarray(pos, float) - Y * .93 * hs; k = hs / .37; A0 = np.asarray(at, float)
            out.append(bl.tube_mesh('cuff_t', [c0 + Y * .01, c0 - Y * .055], .133 * k, cuf, seg=24))
            out.append(bl.tube_mesh('sleeve_t', S.catmull([c0 - Y * .05, c0 - Y * .16, c0 + np.array([0, .20, -.22]), np.array([c0[0] * .9 + A0[0] * .1, A0[1] + .32, A0[2] - .26])], 8), .124 * k, slv, seg=24))
    return out


# ------------------------------------------------------------------------------------------------ the bell
def desk_bell(pm, r=.12, name='bell'):
    """A brass desk bell on a black base, standing on z = 0. Returns (root, the plunger's top)."""
    root = bl.empty(name)
    o = bl.lathe(name + '_base', [(.001, 0), (r * 1.30, 0), (r * 1.34, .008), (r * 1.32, .024), (r * 1.22, .034), (r * 1.06, .038), (.001, .038)], pm['japan'], seg=96); o.parent = root
    top = .042 + .70 * r
    dome = [(r * 1.03, .036), (r * 1.045, .042)] + [(r * math.cos(a), .042 + .70 * r * math.sin(a)) for a in np.radians(np.linspace(3, 86, 18))] + [(.009, top)]
    o = bl.lathe(name + '_dome', dome, pm['brass_b'], seg=128); o.parent = root
    o = bl.lathe(name + '_rod', [(.001, top - .004), (.0075, top - .004), (.0075, top + .028), (.001, top + .028)], pm['brass'], seg=24); o.parent = root
    o = bl.lathe(name + '_button', [(.001, top + .024), (.020, top + .024), (.022, top + .030), (.019, top + .039), (.001, top + .041)], pm['brass_b'], seg=48); o.parent = root
    return root, top + .041
