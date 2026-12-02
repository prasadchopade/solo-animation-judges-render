# Direction 3's set: a 1970s living room at night. A wooden television as big as a theatre, a sofa, a standard lamp.
import numpy as np, bpy, math
from mathutils import Matrix, Vector
from jl import bl, sdf as S, mats as M, garment as G
from jl.sdf import srgb
from d1.judges import rrect
from d1.theatre import velvet_curtain, swag, beam, beam_mat
from .woodman import wood3d


def wallpaper(name, scale=1.15):
    """Big rounded seventies circles, printed a little off."""
    m, t = M.new(name); co = M.coord(t); sp = M.nd(t, 'ShaderNodeSeparateXYZ', {0: co})
    u = M.mth(t, 'MULTIPLY', sp.outputs[0], scale); v = M.mth(t, 'MULTIPLY', sp.outputs[2], scale)
    row = M.mth(t, 'FLOOR', v); u = M.mth(t, 'ADD', u, M.mth(t, 'MULTIPLY', M.mth(t, 'PINGPONG', row, 1.0), .5))
    fu = M.mth(t, 'SUBTRACT', M.mth(t, 'FRACT', u), .5); fv = M.mth(t, 'SUBTRACT', M.mth(t, 'FRACT', v), .5)
    p4 = M.mth(t, 'POWER', M.mth(t, 'ADD', M.mth(t, 'POWER', M.mth(t, 'ABSOLUTE', fu), 3.0), M.mth(t, 'POWER', M.mth(t, 'ABSOLUTE', fv), 3.0)), 1 / 3)
    c = M.ramp(t, p4, [(0, srgb('#f1d9a6')), (.11, srgb('#f1d9a6')), (.112, srgb('#e08a2c')), (.22, srgb('#e08a2c')), (.222, srgb('#a5411b')), (.33, srgb('#a5411b')), (.332, srgb('#f1d9a6')), (.38, srgb('#f1d9a6')), (.382, srgb('#6b2c14')), (1, srgb('#6b2c14'))], 'CONSTANT')
    n = M.noise(t, co, 14, 4, .6); c = M.mixc(t, 1.0, c, M.ramp(t, n, [(.3, (.50, .48, .46)), (.7, (.64, .61, .58))]), 'MULTIPLY')
    M.out(t, M.principled(t, color=c, rough=.72, spec=.25, normal=M.bump(t, M.noise(t, co, 90, 3, .7), .2, .004))); return m


def corduroy(name, color, light):
    m, t = M.new(name); co = M.coord(t); uv = M.attr(t, 'uv2', 'Vector'); sp = M.nd(t, 'ShaderNodeSeparateXYZ', {0: uv})
    w = M.mth(t, 'SINE', M.mth(t, 'MULTIPLY', sp.outputs[0], 2 * math.pi * 62)); r = M.maprange(t, w, -1, 1)
    lw = M.nd(t, 'ShaderNodeLayerWeight', {'Blend': .4}); base = M.mixc(t, M.mth(t, 'POWER', lw.outputs['Facing'], 1.5).outputs[0], color, light)
    base = M.mixc(t, r.outputs[0], tuple(c * .45 for c in color), base); n = M.noise(t, co, 3.5, 4, .6, .4); base = M.mixc(t, 1.0, base, M.ramp(t, n, [(.3, (.74, .73, .72)), (.7, (1.14, 1.12, 1.10))]), 'MULTIPLY')
    b = M.bump(t, w, .85, .010); b = M.bump(t, M.noise(t, co, 110, 3, .7), .3, .004, b)
    M.out(t, M.principled(t, color=base, rough=.86, spec=.12, sheen=.9, sheen_rough=.35, sheen_tint=tuple(min(1, c * 1.6 + .1) for c in light), normal=b)); return m


def materials():
    m = {}
    m['cab'] = wood3d('big_cab', srgb('#3b1c0c'), srgb('#9a5f31'), (1, .06, .1), 9, rough=.28, coat=.7, off=(.9, .6, 0))
    m['cab2'] = wood3d('big_cab2', srgb('#2b140a'), srgb('#6f4123'), (1, .06, .1), 9, rough=.32, coat=.6, off=(.9, .6, 0))
    m['brass'] = M.metal('r_brass', (.84, .60, .26), .18, .10)
    m['chrome'] = M.metal('r_chrome', (.86, .87, .88), .08, .06)
    m['mask'] = M.plain('r_mask', srgb('#d9cdb0'), .35, coat=.4)
    m['velvet'] = M.velvet('r_velvet', srgb('#053b43'), srgb('#2aa6a8'))
    m['velvet_d'] = M.velvet('r_velvet_d', srgb('#042a30'), srgb('#1d7f84'))
    m['gold'] = M.fibre('r_gold', .4, .4, color=srgb('#d6a536'))
    m['cord'] = corduroy('r_cord', srgb('#b8430f'), srgb('#f08a3c'))
    m['cord2'] = corduroy('r_cord2', srgb('#c98a1e'), srgb('#f2c765'))
    m['wall'] = wallpaper('r_wall')
    m['floor'] = M.wood('r_floor', srgb('#5a2f14'), srgb('#c58a50'), .9, 'X', .42, coat=.2, ring=7)
    m['grille'] = __import__('d3.tellies', fromlist=['grille']).grille('r_grille', srgb('#a98d55'), srgb('#3c2d1a'))
    m['cream'] = M.plain('r_cream', srgb('#f0e6cd'), .3, coat=.5)
    return m


def big_tv(m, x0, x1, z0, z1, ox0, ox1, oz0, oz1, y=-.55, depth=.5):
    """The giant set: cabinet, rounded tube opening, chrome trim, dials, legs, rabbit ears. Opening at ox0..ox1, oz0..oz1."""
    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
    outer = rrect(x1 - x0, z1 - z0, .16, 14, cx, cz); ow, oh = ox1 - ox0, oz1 - oz0; ocx, ocz = (ox0 + ox1) / 2, (oz0 + oz1) / 2

    def tube(sc=0.0, r=.42):
        n = 4.2; a = np.linspace(0, 2 * np.pi, 160, endpoint=False); return np.stack([ocx + (ow / 2 + sc) * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** (2 / n), ocz + (oh / 2 + sc) * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** (2 / n)], 1)
    o = bl.extrude_poly('tv_front', outer, .20, m['cab'], .030, 6, holes=(tube(.10)[::-1],)); o.location = (0, y, 0)
    for s0, s1, mt, yy, dp in ((.105, .060, m['chrome'], y - .085, .10), (.065, -.01, m['mask'], y + .02, .24)):
        q = bl.extrude_poly('tv_trim', tube(s0), dp, mt, .020, 5, holes=(tube(s1)[::-1],)); q.location = (0, yy, 0)
    inner = rrect(x1 - x0 - .10, z1 - z0 - .10, .12, 10, cx, cz)
    q = bl.extrude_poly('tv_shell', outer, depth, m['cab'], .02, 3, holes=(inner[::-1],)); q.location = (0, y + depth / 2 + .08, 0)
    # the control panel on the right
    px0, px1 = ox1 + .13, x1 - .07; pc = (px0 + px1) / 2; pw = px1 - px0
    if pw > .2:
        q = bl.extrude_poly('tv_panel', rrect(pw, oh * .96, .06, 8, pc, ocz), .05, m['cab2'], .012, 3); q.location = (0, y - .105, 0)
        q = bl.extrude_poly('tv_panel_rim', rrect(pw + .02, oh * .96 + .02, .07, 8, pc, ocz), .03, m['brass'], .008, 2); q.location = (0, y - .098, 0)
        from PIL import Image, ImageDraw, ImageFont
        zt = oz1 - .42; R = pw * .40
        for (zc, rr, num, rot) in ((zt, R, True, 0), (zt - R * 2.55, R * .86, False, 60)):
            d = bl.lathe('dial', [(.001, .03), (rr, .03), (rr, .0)][::-1], m['cream'], seg=96); d.rotation_euler = (math.radians(90), 0, 0); d.location = (pc, y - .13, zc)
            k = bl.lathe('dialk', [(.001, .12), (rr * .50, .115), (rr * .60, .08), (rr * .64, .03)][::-1], m['brass'], seg=64); k.rotation_euler = (math.radians(90), 0, 0); k.location = (pc, y - .13, zc)
            if num:
                ink = M.plain('dialink', (.02, .015, .01), .5)
                for i in range(12):
                    an = math.radians(90 - 30 * (i + 1 - 5)); n_ = bl.text('n', str(i + 1), 'fonts/BarlowCondensed-Bold.ttf', rr * .26, ink, .004); n_.location = (pc + rr * .80 * math.cos(an), y - .164, zc + rr * .80 * math.sin(an))
                pt = bl.bevel_box('ptr', (rr * .09, .03, rr * .46), m['cream'], .006, 2, loc=(pc, y - .25, zc + rr * .30))
            else:
                pt = bl.bevel_box('ptr', (rr * .09, .03, rr * .5), m['cream'], .006, 2, loc=(pc, y - .25, zc)); pt.rotation_euler = (0, math.radians(rot), 0)
        zs = zt - R * 4.1; n = 9; hh = (zs - oz0 - .10) / n
        g = bl.extrude_poly('spk', rrect(pw * .80, zs - oz0 - .06, .03, 6, pc, (zs + oz0) / 2), .02, m['grille'], .004, 2); g.location = (0, y - .128, 0)
        for i in range(n):
            bl.bevel_box('slat', (pw * .84, .045, hh * .34), m['cab'], .010, 3, loc=(pc, y - .145, oz0 + .10 + hh * (i + .5)))
    for s in (-1, 1):
        a = (cx + s * (x1 - x0) * .40, y + .15, z0); b = (cx + s * (x1 - x0) * .455, y + .05, z0 - .95); bl.tube_mesh('leg', [a, ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2), b], np.array([.085, .065, .042]), m['cab2'], seg=24)
        f = bl.tube_mesh('ferr', [(b[0], b[1], b[2] + .12), b], .046, m['brass'], seg=20)
    # rabbit ears
    base = bl.lathe('earbase', [(.26, 0), (.25, .05), (.16, .12), (.07, .16), (.001, .17)], m['cream'], seg=64, loc=(cx - .1, y + .25, z1)); _ = (base, f)
    for s in (-1, 1):
        bl.tube_mesh('ear', [(cx - .1 + s * .03, y + .25, z1 + .14), (cx - .1 + s * .55, y + .27, z1 + .85), (cx - .1 + s * 1.10, y + .28, z1 + 1.62)], np.array([.022, .017, .012]), m['chrome'], seg=14)


def neon(name, strokes, r, mat, loc, scale=1.0, tubecaps=None):
    root = bl.empty(name, loc); root.scale = (scale,) * 3
    for p in strokes:
        q = bl.tube_mesh(name, S.catmull([(x, 0, z) for x, z in p], 10), r, mat, seg=14); q.parent = root
        if tubecaps:
            for e in (p[0], p[-1]):
                c = bl.tube_mesh('cap', [(e[0], .0, e[1]), (e[0], .03, e[1]), (e[0], .06, e[1])], r * 1.25, tubecaps, seg=12); c.parent = root
    return root


YOU_NEON = [[(-1.00, .42), (-.90, .12), (-.74, -.02), (-.58, .14), (-.50, .44)], [(-.50, .44), (-.56, -.05), (-.66, -.40), (-.86, -.54), (-1.02, -.44)],
            [(-.02, .40), (-.24, .26), (-.28, -.08), (-.06, -.24), (.16, -.08), (.14, .26), (-.02, .40)],
            [(.46, .42), (.44, .02), (.54, -.22), (.72, -.22), (.86, .00), (.92, .42), (.90, .05), (.96, -.20), (1.10, -.16)]]


def sofa(m, top_z, y, centres, w, you=2, height=1.6, depth=.34):
    """The back of the sofa, seen from behind: fat corduroy cushions, piping, buttons."""
    fns = []
    for i, cx in enumerate(centres):
        f = S.box((cx, y, top_z - height / 2), (w / 2 - .004, depth / 2, height / 2), .060); f = S.union(f, S.inter(S.ellip((cx, y, top_z - .62), (w * .72, depth * .66, .86)), S.box((cx, y, top_z - height / 2), (w / 2 - .012, depth, height / 2 - .02), .05), k=.04), k=.05)
        btn = []
        fn = f
        for bx, bz in btn:
            fn = S.sub(fn, S.ellip((bx, y - depth * .66, bz), (.10, .12, .10)), k=.12)

        fns.append(fn)

        def uv(P, N, cx=cx): return np.stack([P[:, 0] - cx, P[:, 2]], 1)
        bl.sculpt('cush', fn, (cx - w / 2 - .05, y - .5, top_z - height - .05), (cx + w / 2 + .05, y + .4, top_z + .12), .013, m['cord2'] if i == you else m['cord'], disp=lambda P, N: S.fbm(P * 2.2, 3, 4 + i) * .018, uv=uv)
        for bx, bz in btn:
            o = bl.lathe('sbtn', [(.001, .02), (.030, .016), (.040, .004), (.036, -.01)][::-1], m['cord2'] if i == you else m['cord'], seg=32); o.rotation_euler = (math.radians(90), 0, 0); o.location = (bx, y - depth * .52, bz)
        pip = [(cx + (w / 2 - .012) * np.sign(np.cos(a)) * abs(np.cos(a)) ** .10, y - depth * .34, top_z - height / 2 + (height / 2 - .022) * np.sign(np.sin(a)) * abs(np.sin(a)) ** .06) for a in np.linspace(0, 2 * np.pi, 160, endpoint=False)]
        bl.tube_mesh('pipe', pip, .016, M.felt('pipe%d' % i, srgb('#5a1f0c') if i != you else srgb('#8a4a10'), scale=3), seg=10, closed=True)
    return fns


def standard_lamp(m, x, y, z_shade, r=.42, h=.50, power=30, floor=-2.0):
    """A pleated shade with a fringe, lit from inside."""
    mt, t = M.new('shade'); sp = M.nd(t, 'ShaderNodeSeparateXYZ', {0: M.coord(t)}); g = M.maprange(t, sp.outputs[2], -h / 2, h / 2, .55, 1.0)
    e = M.nd(t, 'ShaderNodeEmission', {0: M.mixc(t, g.outputs[0], (1.0, .30, .06), (1.0, .50, .16)), 1: 1.7}); d = M.principled(t, color=srgb('#d9873a'), rough=.85, sheen=.4); ad = M.nd(t, 'ShaderNodeAddShader', {0: e, 1: d}); M.out(t, ad)
    n, seg = 10, 240; th = np.linspace(0, 2 * np.pi, seg, endpoint=False); V = []
    for k in range(n + 1):
        f = k / n; rr = (r * (1 - .38 * f)) * (1 + .020 * np.sign(np.sin(th * 40))); V.append(np.stack([rr * np.cos(th), rr * np.sin(th), np.full(seg, -h / 2 + h * f)], 1))
    q = []
    for k in range(n):
        a = k * seg + np.arange(seg); b = k * seg + (np.arange(seg) + 1) % seg; q.append(np.stack([a, b, b + seg, a + seg], 1))
    o = bl.make_mesh('shade', np.concatenate(V), np.concatenate(q), mt); o.location = (x, y, z_shade)
    rng = np.random.default_rng(3); k = 700; a = rng.random(k) * 6.28; L = .10 + .02 * rng.random(k); p = np.stack([x + r * np.cos(a), y + r * np.sin(a), np.full(k, z_shade - h / 2)], 1); s = np.linspace(0, 1, 5)
    bl.strands('lfr', p[:, None] + np.stack([np.zeros((k, 5)), np.zeros((k, 5)), -L[:, None] * s[None]], -1), .006, M.fibre('lfr', .5, .4, color=srgb('#d9a03a')))
    for rr, zz in ((r * 1.01, -h / 2), (r * .63, h / 2)):
        bl.tube_mesh('lring', [(x + rr * np.cos(a_), y + rr * np.sin(a_), z_shade + zz) for a_ in np.linspace(0, 2 * np.pi, 80, endpoint=False)], .012, m['brass'], seg=8, closed=True)
    bl.lathe('lpole', [(.030, floor), (.030, z_shade - .5), (.05, z_shade - .48), (.026, z_shade - .44), (.026, z_shade + .2)], m['cab2'], seg=32, loc=(x, y, 0))
    l = bl.light('POINT', (x, y, z_shade - .05), None, power, (1, .60, .28), .10, name='lamp'); _ = l


def remote(m, loc, rot=(0, 0, 0), scale=1.0):
    root = bl.empty('remote', loc, rot, scale)
    b = bl.bevel_box('rem', (.19, .075, .42), M.plain('rem', srgb('#2b2320'), .35, coat=.5), .022, 4); b.parent = root; q = bl.bevel_box('remf', (.165, .012, .395), m['cream'], .006, 2, loc=(0, -.038, 0)); q.parent = root
    for i in range(2):
        for j in range(2):
            k = bl.bevel_box('remb', (.046, .020, .034), m['cab2'], .006, 2, loc=(-.038 + .076 * j, -.050, -.165 + .052 * i)); k.parent = root
    for zz, col in ((.115, (.03, .62, .16)), (-.015, (.80, .03, .02))):                  # your two votes
        k = bl.lathe('remr', [(.001, .040), (.044, .036), (.060, .016), (.060, 0)][::-1], M.emit('remr%d' % int(zz > .05), col, .7), seg=40); k.rotation_euler = (math.radians(90), 0, 0); k.location = (0, -.040, zz); k.parent = root
        wm = M.plain('remw', (.95, .93, .88), .5)
        for seg_ in ([[(-.026, .0), (-.008, -.022), (.028, .026)]] if zz > .05 else [[(-.022, -.022), (0, 0), (.022, .022)], [(-.022, .022), (0, 0), (.022, -.022)]]):
            q = bl.tube_mesh('remk', [(x_, -.082, zz + z_) for x_, z_ in seg_], .0075, wm, seg=8); q.parent = root
    return root


def lava_lamp(m, loc, scale=1.0, seed=2):
    root = bl.empty('lava', loc, (0, 0, 0), scale)
    for pr in ([(.15, 0), (.16, .02), (.075, .30), (.085, .33), (.001, .33)], [(.001, .98), (.045, .97), (.078, .86), (.001, .85)]):
        o = bl.lathe('lv', pr, m['brass'], seg=64); o.parent = root
    body = lambda z: np.interp(z, [.30, .42, .86], [.085, .118, .072])
    zz = np.linspace(.31, .87, 24); mt, t = M.new('lava_l'); sp = M.nd(t, 'ShaderNodeSeparateXYZ', {0: M.coord(t)}); g = M.maprange(t, sp.outputs[2], .3, .9); c = M.mixc(t, g.outputs[0], (1.0, .22, .04), (.75, .05, .25))
    e = M.nd(t, 'ShaderNodeEmission', {0: c, 1: 1.5}); gl = M.principled(t, color=(.8, .2, .1), rough=.05, spec=.5, coat=1.0); M.out(t, M.nd(t, 'ShaderNodeAddShader', {0: e, 1: gl}))
    o = bl.lathe('lvl', [(body(z), z) for z in zz], mt, seg=64); o.parent = root
    rng = np.random.default_rng(seed); blobs = [S.ellip((rng.normal() * .012, -.05, z), (r, r, r * 1.2)) for z, r in ((.36, .075), (.47, .048), (.60, .058), (.71, .036), (.80, .030))]
    q = bl.sculpt('blob', S.union(*blobs, k=.05), (-.15, -.2, .25), (.15, .1, .95), .010, M.emit('lava_b', (1.0, .62, .18), 5)); q.parent = root
    return root


def frame(m, loc, w, h, tilt, draw):
    """A little framed picture on top of the set."""
    root = bl.empty('frame', loc, (-8, tilt, 0)); o = bl.extrude_poly('fr', rrect(w, h, .02), .05, m['brass'], .010, 3, holes=(rrect(w * .78, h * .80, .01)[::-1],)); o.parent = root
    from PIL import Image, ImageDraw
    im = Image.new('RGB', (200, 240), (214, 196, 160)); draw(ImageDraw.Draw(im)); img = M.image_np('pic', (np.asarray(im, np.float32) / 255) ** 2.2); P = rrect(w * .80, h * .82, .01); lo, hi = P.min(0), P.max(0)
    mt, t = M.new('pic'); ti = M.nd(t, 'ShaderNodeTexImage', {0: M.attr(t, 'uv2', 'Vector')}); ti.image = img; M.out(t, M.principled(t, color=ti.outputs[0], rough=.3, coat=.8))
    q = bl.make_mesh('pic', np.stack([P[:, 0], np.full(len(P), .0), P[:, 1]], 1), np.arange(len(P))[None], mt, uv=(P - lo) / (hi - lo), smooth=False); q.parent = root; return root


def lace(name, color, z0=-9.0):
    m, t = M.new(name); uv = M.attr(t, 'uv2', 'Vector'); sp = M.nd(t, 'ShaderNodeSeparateXYZ', {0: uv}); co = M.coord(t)
    a = M.mth(t, 'MULTIPLY', M.mth(t, 'SINE', M.mth(t, 'MULTIPLY', sp.outputs[0], 190)), M.mth(t, 'SINE', M.mth(t, 'MULTIPLY', sp.outputs[1], 190)))
    hole = M.mth(t, 'MULTIPLY', M.maprange(t, a, .45, .62), M.maprange(t, sp.outputs[1], z0 + .010, z0)); base = M.mixc(t, hole.outputs[0], color, tuple(c * .30 for c in color)); n = M.noise(t, co, 60, 4, .7)
    b = M.bump(t, M.mth(t, 'MULTIPLY', a, M.maprange(t, sp.outputs[1], z0 + .010, z0, .25, 1.0)), .5, .006); b = M.bump(t, n, .3, .004, b); M.out(t, M.principled(t, color=base, rough=.9, sheen=.4, normal=b)); return m


def doily(fn, cx, top, y0, name, ink, w=.335, h=.27, seed=0, scallops=5):
    """A crocheted cover over the back of a seat, with a name stitched on it."""
    from d1.theatre import painted_letters
    n = 60; xs = np.linspace(w / 2, -w / 2, n); bot = [(cx + x, top - h - .030 * abs(math.sin((x / w + .5) * scallops * math.pi))) for x in xs]
    poly = [(cx - w / 2, top - .012), (cx + w / 2, top - .012)] + bot
    V, Q, xz, drop = G.conform(fn, poly, start=y0 - 1.6, offset=.010, thick=.014, h=.008); o = bl.make_mesh('doily', V, Q, lace('lace%d' % seed, srgb('#f3ead4'), top - h + .035), uv=xz)
    p, nn = drop([(cx, top - h * .40)]); e = bl.empty('dn', tuple(float(v) for v in p[0] + nn[0] * .027), (math.degrees(math.atan2(nn[0][2], -nn[0][1])) * -1, 0, 0))
    lines = name.split('|'); ik = M.plain('dink%d' % seed, srgb(ink), .7)
    for k, l in enumerate(lines):
        painted_letters(l, .136 if len(lines) == 1 else .120, ik, e, 0, (.064 if k == 0 else -.044) if len(lines) == 2 else 0, seed=seed, maxw=w * .93, jitter=.12, spacing=1.04, depth=.003, bevel=0.0, offset=-.0020)
    return o


def caption(lines, p0, p1, y, sizes, band='#0c0d12', inks=('#ffffff', '#ffd98a')):
    """The caption along the bottom of the picture, the way telly does it: a name, and what he claims."""
    cx, cz, w, h = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2, p1[0] - p0[0], p1[1] - p0[1]
    o = bl.extrude_poly('cband', rrect(w, h, .02, 6, cx, cz), .010, M.plain('cband', srgb(band), .35, coat=.4), .002, 2); o.location = (0, y, 0)
    o = bl.extrude_poly('cbar', rrect(.045, .400, .008, 4, p0[0] + .075, p1[1] - .255), .012, M.emit('cbar', srgb('#ff5a36'), 2.0), .002, 2); o.location = (0, y - .008, 0)
    zz = (p1[1] - .150, p1[1] - .372)
    for t_, z, sz, ink in zip(lines, zz, sizes, inks):
        t = bl.text('cap', t_, 'fonts/BarlowCondensed-Bold.ttf', sz, M.emit('capi' + ink, srgb(ink), 1.5), .004, align='LEFT'); t.location = (p0[0] + .135, y - .012, z)

