# Direction 1's set: a toy theatre built from found things on a sewing table. Cotton reels for columns, thimbles for
# spotlights, a tea strainer for a microphone, bottle caps for footlights, a shaving mirror, a hand-painted chair.
import numpy as np, bpy, math
from mathutils import Matrix, Vector
from jl import bl, sdf as S, mats as M, garment as G, wool as W
from jl.sdf import srgb

THREADS = ['#143f47', '#8f6320', '#6b2018', '#9a8f78', '#1c3550', '#143f47', '#6b2018', '#8f6320']


def painted_wood(name, paint, wood=(.30, .17, .08), wear=.5, rough=.55, scale=1.0):
    """Old paint: rubbed through on the edges and in patches."""
    m, t = M.new(name); co = M.coord(t)
    geo = M.nd(t, 'ShaderNodeNewGeometry')
    pt = M.maprange(t, geo.outputs['Pointiness'], .515, .56)
    n1 = M.noise(t, co, 4.5 * scale, 5, .7, .4); n2 = M.noise(t, co, 22 * scale, 4, .7)
    edge = M.mth(t, 'MULTIPLY', pt, M.maprange(t, n2.outputs[0], .30, .60))
    patch = M.maprange(t, n1.outputs[0], .68 - .10 * wear, .72 - .10 * wear)
    f = M.mth(t, 'MAXIMUM', edge, patch, clamp=True)
    gr = M.noise(t, M.nd(t, 'ShaderNodeVectorMath', {0: co, 1: (26 * scale, 26 * scale, 2.2 * scale)}, operation='MULTIPLY'), 1.0, 4, .6)
    wd = M.mixc(t, gr.outputs[0], tuple(c * .45 for c in wood), tuple(min(1, c * 1.5) for c in wood))
    pc = M.mixc(t, 1.0, paint, M.ramp(t, n1, [(.3, (.80, .80, .80)), (.7, (1.08, 1.07, 1.05))]), 'MULTIPLY')
    base = M.mixc(t, f, pc, wd)
    h = M.mth(t, 'ADD', M.mth(t, 'MULTIPLY', f, -.6), M.mth(t, 'MULTIPLY', gr.outputs[0], .25))
    b = M.bump(t, h, .45, .006); b = M.bump(t, n2, .15, .004, b)
    M.out(t, M.principled(t, color=base, rough=M.maprange(t, f, 0, 1, rough, .78), spec=.4, normal=b)); return m


def spool(mats, i, r=.27, h=.46, parent=None, z=0.0, rot=0.0):
    """One cotton reel."""
    c = mats['threads'][i % len(mats['threads'])]
    fl = .055
    w = bl.lathe('reel_lo', [(.001, 0), (r * .96, 0), (r, .012), (r, fl - .012), (r * .95, fl), (r * .62, fl + .02), (.001, fl + .02)][::-1], mats['birch'], seg=72); w2 = bl.lathe('reel_hi', [(.001, h), (r * .30, h), (r * .34, h - .006), (r * .95, h), (r, h - .012), (r, h - fl + .012), (r * .95, h - fl), (r * .62, h - fl - .02), (.001, h - fl - .02)], mats['birch'], seg=72)
    n = 70; zz = np.linspace(fl, h - fl, n); prof = [(r * (.80 + .035 * np.sin(np.pi * (k / (n - 1))) + .010 * np.sin(k * 2.4)), z_) for k, z_ in enumerate(zz)]
    th = bl.lathe('thread', prof, c, seg=96)
    for o in (w, w2, th):
        o.location = (0, 0, z); o.rotation_euler = (0, 0, rot)
        if parent: o.parent = parent


def thread_mat(name, color):
    m, t = M.new(name); co = M.coord(t); sp = M.nd(t, 'ShaderNodeSeparateXYZ', {0: co})
    nz = M.noise(t, co, 3, 2, .5)
    ph = M.mth(t, 'ADD', M.mth(t, 'MULTIPLY', sp.outputs[2], 330.0), M.mth(t, 'MULTIPLY', nz.outputs[0], 9.0))
    w = M.mth(t, 'SINE', ph)
    w2 = M.mth(t, 'SINE', M.mth(t, 'ADD', M.mth(t, 'MULTIPLY', sp.outputs[2], 300.0), M.mth(t, 'MULTIPLY', M.mth(t, 'ARCTAN2', sp.outputs[1], sp.outputs[0]), 5.0)))
    base = M.mixc(t, M.maprange(t, w, -1, 1).outputs[0], tuple(c * .55 for c in color), tuple(min(1, c * 1.18) for c in color))
    b = M.bump(t, M.mth(t, 'ADD', w, M.mth(t, 'MULTIPLY', w2, .5)), .55, .006)
    M.out(t, M.principled(t, color=base, rough=.45, spec=.4, sheen=.5, sheen_rough=.3, normal=b)); return m


def beam_mat(name, color=(1, .86, .62), strength=.10, power=1.6):
    """Light in dusty air: a cone that glows more in its middle and near the lamp."""
    m, t = M.new(name)
    uv = M.attr(t, 'uv2', 'Vector'); sp = M.nd(t, 'ShaderNodeSeparateXYZ', {0: uv})
    lw = M.nd(t, 'ShaderNodeLayerWeight', {'Blend': .5}); core = M.mth(t, 'POWER', M.mth(t, 'SUBTRACT', 1.0, lw.outputs['Facing']), power)
    fade = M.mth(t, 'POWER', M.mth(t, 'SUBTRACT', 1.0, sp.outputs[1]), 1.15)
    nz = M.noise(t, M.coord(t), 1.1, 4, .6); ns = M.maprange(t, nz.outputs[0], .25, .75, .55, 1.25)
    a = M.mth(t, 'MULTIPLY', M.mth(t, 'MULTIPLY', core, fade), ns)
    e = M.nd(t, 'ShaderNodeEmission', {0: (*color, 1), 1: M.mth(t, 'MULTIPLY', a, strength)}); tr = M.nd(t, 'ShaderNodeBsdfTransparent')
    add = M.nd(t, 'ShaderNodeAddShader', {0: e, 1: tr}); M.out(t, add)
    return m


def beam(a, b, r0, r1, mat):
    a, b = np.array(a, float), np.array(b, float); R = S.frame(b - a); L = np.linalg.norm(b - a); seg, n = 64, 24
    th = np.linspace(0, 2 * np.pi, seg, endpoint=False); V, uv = [], []
    for k in range(n + 1):
        f = k / n; r = r0 + (r1 - r0) * f
        V.append(a + (R @ np.stack([r * np.cos(th), r * np.sin(th), np.full(seg, f * L)])).T); uv.append(np.stack([th, np.full(seg, f)], 1))
    q = []
    for k in range(n):
        i = k * seg + np.arange(seg); j = k * seg + (np.arange(seg) + 1) % seg; q.append(np.stack([i, j, j + seg, i + seg], 1))
    o = bl.make_mesh('beam', np.concatenate(V), np.concatenate(q), mat, uv=np.concatenate(uv))
    o.visible_shadow = False; o.visible_diffuse = False; o.visible_glossy = False
    return o


def velvet_curtain(name, x0, x1, y, z0, z1, folds, amp, mat, seed=0, nx=700, nz=60, gather=0.0, hem=.0, sag=0.0):
    """Heavy folds that breathe a little and break on the floor."""
    rng = np.random.default_rng(seed); x = np.linspace(x0, x1, nx); z = np.linspace(z0, z1, nz); X, Z = np.meshgrid(x, z, indexing='ij')
    ph = S.fbm(np.stack([x * .9 + seed, np.zeros(nx), np.zeros(nx)], 1).astype(np.float32), 3, seed) * 2.6
    u = (x - x0) * folds + ph; f = np.sin(u); f = np.sign(f) * np.abs(f) ** .75
    am = amp * (1 + .45 * np.sin(x * 1.3 + seed))
    t = (Z - z0) / (z1 - z0)
    Y = y + (f * am)[:, None] * (.75 + .35 * (1 - t)) + .04 * np.sin(Z * 2.1 + X * 1.7 + seed) + .025 * np.sin(Z * 5.3 + u[:, None]) * (1 - t)
    Y = Y + hem * np.exp(-((Z - z0) / .12) ** 2) * np.sin(u * 2.3)[:, None] * .6
    X = X + gather * (1 - t) * np.sin(u)[:, None] * .03
    V = np.stack([X, Y, Z + sag * np.sin((X - x0) / (x1 - x0) * np.pi) * 0], -1).reshape(-1, 3)
    i = (np.arange(nx - 1)[:, None] * nz + np.arange(nz - 1)[None]).ravel(); _ = rng
    return bl.make_mesh(name, V, np.stack([i, i + nz, i + nz + 1, i + 1], 1), mat)


def swag(x0, x1, y, ztop, drop, mat, fringe, seed=0, n=90, rows=40):
    """A scalloped pelmet with draped folds and a gold fringe."""
    x = np.linspace(x0, x1, n); V = []
    for k in range(rows):
        f = k / (rows - 1); u = (x - x0) / (x1 - x0)
        z = ztop - drop * f * (.35 + .65 * np.sin(np.pi * u))
        yy = y - .10 * np.sin(np.pi * u) * np.sin(f * 3.1) - .045 * np.sin(f * 17 + 1.2 * np.sin(u * np.pi) * 3 + seed) * np.sin(np.pi * u) ** .5
        V.append(np.stack([x, yy, z], 1))
    last = V[-1]; V = np.concatenate(V); q = []
    for k in range(rows - 1):
        a = k * n + np.arange(n - 1); q.append(np.stack([a, a + 1, a + 1 + n, a + n], 1))
    bl.make_mesh('swag', V, np.concatenate(q), mat)
    rng = np.random.default_rng(seed); m = int((x1 - x0) * 330); u = rng.random(m); p = np.stack([np.interp(u, np.linspace(0, 1, n), last[:, c]) for c in range(3)], 1)
    L = .13 + .03 * rng.random(m); pts = p[:, None] + np.stack([rng.normal(size=(m, 1)) * .004 * np.linspace(0, 1, 6)[None], rng.normal(size=(m, 1)) * .006 * np.linspace(0, 1, 6)[None] - .01, -L[:, None] * np.linspace(0, 1, 6)[None]], -1)
    bl.strands('fringe', pts, .0045, fringe)
    c = bl.tube_mesh('braid', last + [0, -.006, 0], .018, fringe, seg=10); _ = c


def mirror(loc, look_from, look_at, r=.58, mats=None, bulbs=16, power=16, curve=0.0):
    """The shaving mirror with bulbs, turned so that look_from sees look_at in it."""
    m = np.array(loc, float); c = np.array(look_from, float); h = np.array(look_at, float)
    n = (c - m) / np.linalg.norm(c - m) + (h - m) / np.linalg.norm(h - m); n /= np.linalg.norm(n)
    mir, t = M.new('mirror'); M.out(t, M.principled(t, color=(.93, .93, .93), metal=1.0, rough=.010))
    root = bl.empty('mirror', tuple(m)); root.rotation_euler = Matrix(S.frame(n).tolist()).to_euler()
    gl = bl.lathe('mglass', [(x, (x * x - r * r) / (2 * curve) if curve else 0) for x in np.linspace(0, r, 40)], mir, seg=128); gl.parent = root
    fr = bl.lathe('mframe', [(r - .02, .015), (r, .042), (r + .05, .055), (r + .10, .022), (r + .10, -.045), (r - .02, -.06)], mats['brass'], seg=128); fr.parent = root
    bk = bl.lathe('mback', [(.001, -.07), (r + .06, -.05)], mats['brass'], seg=96); bk.parent = root
    e = M.emit('mbulb', bl.kelvin(2800), power)
    for i in range(bulbs):
        a = 2 * np.pi * (i + .5) / bulbs
        b = bl.lathe('mb', [(.001, .060), (.026, .052), (.044, .020), (.036, -.015), (.022, -.035), (.001, -.04)][::-1], e, seg=28); b.parent = root; b.location = ((r + .05) * np.cos(a), (r + .05) * np.sin(a), .085)
        k = bl.lathe('mbk', [(.030, .058), (.034, .05), (.034, .03), (.001, .03)][::-1], mats['brass'], seg=24); k.parent = root; k.location = ((r + .05) * np.cos(a), (r + .05) * np.sin(a), .0)
    st = [(m[0] + .06, m[1] + .14, 0.0), (m[0] + .06, m[1] + .14, m[2] * .5), (m[0] + .03, m[1] + .12, m[2] - r * .55)]
    bl.tube_mesh('mstand', S.catmull(st, 10), .036, mats['brass'], seg=20)
    bl.lathe('mfoot', [(.001, .0), (.26, .0), (.27, .02), (.22, .05), (.06, .075), (.045, .12), (.001, .12)][::-1], mats['brass'], seg=64, loc=(m[0] + .06, m[1] + .14, 0))
    return root


# letters as bulb paths (unit box)
def letter(ch):
    if ch == 'Y':
        return [[(0, 1), (.5, .48)], [(1, 1), (.5, .48)], [(.5, .48), (.5, 0)]]
    if ch == 'O':
        a = np.linspace(0, 2 * np.pi, 40, endpoint=True); return [[(.5 + .5 * np.cos(t), .5 + .5 * np.sin(t)) for t in a]]
    if ch == 'U':
        a = np.linspace(np.pi, 2 * np.pi, 20); return [[(0, 1), (0, .45)] + [(.5 + .5 * np.cos(t), .42 + .42 * np.sin(t)) for t in a] + [(1, .45), (1, 1)]]


def you_sign(mats, w=.60, h=.30, power=22, bulb_r=.0165, parent=None, paint='#1d2742', letters='#f0dfb4', spacing=.047):
    """The sign: a hand-cut board, red letters painted a bit unevenly, a bulb screwed in every few millimetres."""
    root = bl.empty('you_sign')
    if parent: root.parent = parent
    rng = np.random.default_rng(5); P = np.array([(-w / 2, -h / 2), (w / 2, -h / 2 - .008), (w / 2 + .006, h / 2), (-w / 2 - .004, h / 2 + .006)])
    L = np.vstack([P[i] + (P[(i + 1) % 4] - P[i]) * f for i in range(4) for f in np.linspace(0, 1, 14, endpoint=False)]).reshape(-1, 2); L = L + rng.normal(size=L.shape) * .0016
    o = bl.extrude_poly('you_board', L, .040, painted_wood('you_paint', srgb(paint), wear=.55, scale=3), .006, 3); o.parent = root
    e = M.emit('you_bulb', bl.kelvin(2700), power); red = M.plain('you_red', srgb(letters), .5, bump_s=.3, scale=3)
    lh, lw, gap = h * .62, w * .205, w * .088; x0 = -(3 * lw + 2 * gap) / 2
    lit = []
    for i, ch in enumerate('YOU'):
        ox = x0 + i * (lw + gap); tiltz = (-2.5, 1.5, -1.0)[i]
        for path in letter(ch):
            pts = np.array([(ox + px * lw, -lh / 2 + py * lh + .012 * np.sin(i * 2.1)) for px, py in path])
            c = np.array([ox + lw / 2, 0]); a = np.radians(tiltz); pts = (pts - c) @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + c
            pts3 = [(x, -.0235, z) for x, z in pts]; D = np.array(pts3); ll = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(D, axis=0), axis=1))])
            s = np.linspace(0, ll[-1], 40); Dm = np.stack([np.interp(s, ll, D[:, k]) for k in range(3)], 1) + rng.normal(size=(40, 3)) * [.0012, 0, .0012]
            t = bl.tube_mesh('you_l', Dm, .0335 * (1 + .05 * np.sin(s * 40)), red, seg=12, squash=.20); t.parent = root
            n = max(int(round(ll[-1] / spacing)), 1); closed = ch == 'O'
            for k in range(n if closed else n + 1):
                q = np.array([np.interp(ll[-1] * k / n, ll, D[:, j]) for j in range(3)]); lit.append(q)
    done = []
    for q in lit:
        if any(np.linalg.norm(q - d) < spacing * .55 for d in done): continue
        done.append(q)
        b = bl.lathe('yb', [(.001, .030), (bulb_r * .6, .026), (bulb_r, .014), (bulb_r * .85, .002), (bulb_r * .55, -.004)][::-1], e, seg=20); b.parent = root; b.location = (q[0], q[1] - .006, q[2]); b.rotation_euler = (math.radians(90), 0, 0)
    return root, len(done)


def chair(mats, power=22, sign=True, seat_z=.0, sign_at=.455, sign_w=.66, foot=-.78, tall=1.0):
    """Your chair: an old dolls'-house kitchen chair, seen from behind. Local: seat top at z = 0, back toward -Y."""
    root = bl.empty('you_chair'); blue = mats['chairpaint']
    post = [(.001, -.78), (.030, -.78), (.034, -.74), (.026, -.66), (.036, -.60), (.030, -.52), (.038, -.30), (.034, -.10), (.040, -.04), (.034, .02), (.030, .20), (.036, .28), (.028, .34), (.034, .50), (.026, .62), (.030, .66), (.040, .70), (.036, .75), (.018, .78), (.001, .785)]
    st_ = lambda pr: [(r_, (z_ * tall if z_ > 0 else (z_ if z_ > -.10 else -.10 + (z_ + .10) * (foot + .10) / -.68))) for r_, z_ in pr]
    for s in (-1, 1):
        o = bl.lathe('post', st_(post), blue, seg=36, loc=(s * .290, -.235, 0)); o.rotation_euler = (math.radians(2.5), 0, 0); o.parent = root
        leg = [(.001, -.78), (.028, -.78), (.033, -.74), (.025, -.64), (.036, -.58), (.030, -.46), (.038, -.22), (.030, -.06), (.034, .0), (.001, .0)]
        o = bl.lathe('leg', st_(leg), blue, seg=36, loc=(s * .275, .250, -.02)); o.parent = root
        bl_ = bl.tube_mesh('rung', [(s * .285, -.21, -.46), (s * .283, 0, -.46), (s * .275, .25, -.46)], .019, blue, seg=16); bl_.parent = root
    for z, y in ((-.36, .25), (-.52, -.19)):
        o = bl.tube_mesh('rung', [(-.28, y, z), (0, y, z - .004), (.28, y, z)], .019, blue, seg=16); o.parent = root
    st = S.box((0, 0, -.035), (.335, .300, .035), .030); st = S.sub(st, S.ellip((0, .02, .105), (.28, .26, .105)), k=.05)
    o = bl.sculpt('seat', st, (-.4, -.4, -.1), (.4, .4, .05), .008, blue); o.parent = root
    for z in (.13,):
        o = bl.bevel_box('slat', (.56, .034, .085), blue, .012, 3, loc=(0, -.247 - .012, z)); o.parent = root
    for i in range(3):
        o = bl.lathe('spin', [(.012, .0), (.017, .06), (.012, .12), (.016, .15)], blue, seg=20, loc=((i - 1) * .14, -.245, .0)); o.parent = root
    if sign:
        sg, n = you_sign(mats, sign_w, sign_w * .52, power, parent=root); sg.location = (0, -.285, sign_at); sg.rotation_euler = (math.radians(5), math.radians(-1.6), 0)
        bl.log('you bulbs', n)
    if sign == 'both':
        sg, n = you_sign(mats, sign_w, sign_w * .52, power, parent=root); sg.location = (0, -.200, sign_at); sg.rotation_euler = (0, math.radians(1.2), math.radians(180))
    return root


def thimble_lamp(loc, aim, mats, power=0, scale=1.0):
    """A thimble on a bent wire: the theatre's spotlight."""
    d = np.array(aim, float) - np.array(loc, float); R = S.frame(d); root = bl.empty('thimble', tuple(loc)); root.rotation_euler = Matrix(R.tolist()).to_euler(); root.scale = (scale,) * 3
    pr = [(.150, .20), (.168, .20), (.172, .185), (.160, .17), (.150, -.05), (.130, -.13), (.07, -.175), (.001, -.185)]
    o = bl.lathe('th', pr, mats['thimble'], seg=72); o.parent = root
    inn = bl.lathe('thi', [(.001, -.15), (.11, -.10), (.140, .19)], mats['thimble'], seg=64); inn.parent = root
    if power:
        b = bl.lathe('thb', [(.001, .10), (.06, .08), (.08, .02), (.05, -.05), (.001, -.07)][::-1], M.emit('thb', bl.kelvin(3600), power), seg=32); b.parent = root
    return root


def materials():
    m = {}
    m['threads'] = [thread_mat(f'thr{i}', srgb(c)) for i, c in enumerate(THREADS)]
    m['birch'] = M.wood('birch', srgb('#a9804f'), srgb('#e2c291'), 1.4, 'Z', .5, ring=5)
    m['brass'] = M.metal('t_brass', (.80, .55, .24), .20, .12, dark=(.42, .26, .10))
    m['thimble'] = M.metal('t_thimble', (.72, .71, .68), .24, .12, dark=(.40, .38, .35))
    m['velvet'] = M.velvet('t_velvet', srgb('#4a0c14'), srgb('#c23a36'))
    m['velvet_d'] = M.velvet('t_velvet_d', srgb('#35070f'), srgb('#99282b'))
    m['gold'] = M.fibre('t_gold', .4, .4, color=srgb('#c9982f'))
    m['boards'] = M.wood('t_boards', srgb('#4a2a14'), srgb('#b98350'), .9, 'Y', .45, coat=.12, ring=8)
    m['table'] = M.wood('t_table', srgb('#1d100a'), srgb('#5b3520'), .55, 'X', .40, coat=.25, ring=7)
    m['chairpaint'] = painted_wood('t_chair', srgb('#3f7f86'), wear=.75, scale=2.4)
    m['apron'] = painted_wood('t_apron', srgb('#24505a'), wear=.35, scale=.8)
    m['trim'] = painted_wood('t_trim', srgb('#c9962f'), wear=.35, scale=1.2, rough=.4)
    return m


def calm_boards(name='t_boards_calm'):
    """The Friday Robber's stage boards (opt-in, build(..., boards='calm')): a fine grain running along each board, each board its own
    tone, no big dark rings (the default boards' rings smear into dark streaks under shallow focus and read as leaf shadows)."""
    m, t = M.new(name); co = M.coord(t); rnd = M.nd(t, 'ShaderNodeObjectInfo').outputs['Random']
    g = M.noise(t, M.nd(t, 'ShaderNodeVectorMath', {0: co, 1: (34.0, 1.2, 34.0)}, operation='MULTIPLY'), 3.0, 5, .65)
    base = M.mixc(t, M.maprange(t, g.outputs[0], .3, .7).outputs[0], srgb('#734a2c'), srgb('#9c6b41')); base = M.mixc(t, 1.0, base, M.mixc(t, rnd, (.86, .84, .82), (1.08, 1.06, 1.04)), 'MULTIPLY')
    M.out(t, M.principled(t, color=base, rough=M.maprange(t, g.outputs[0], .3, .7, .48, .62), spec=.3, coat=.06, normal=M.bump(t, g, .15, .004))); return m


def build(m, cam=(0, -12, 2.1), foot_power=26, floor_w=7.4, boards='', apron=''):
    """The stage itself: floor boards, apron, columns, curtains, pelmet, footlights. Opt-ins (the defaults are Gate 2's stage, unchanged):
    boards='calm' the Friday Robber's fine-grained boards (calm_boards); apron='plain' a plain dark apron instead of the speckled paint."""
    rng = np.random.default_rng(3)
    # boards, running away from us, a few nails
    y0, y1 = -2.35, 3.4; n = 13; w = floor_w / n
    nail = m['thimble']; bm = calm_boards() if boards == 'calm' else m['boards']
    for i in range(n):
        x = -floor_w / 2 + w * (i + .5)
        bl.bevel_box('board', (w - .016, y1 - y0, .16), bm, .014, 2, loc=(x, (y0 + y1) / 2 + rng.normal() * .015, -.08 + rng.normal() * .006), rot=(0, 0, 90 * 0))
        for yy in (y0 + .10, 0.2, y1 - .4):
            for s in (-1, 1):
                bl.lathe('nail', [(.020, 0), (.016, .006), (.001, .008)], nail, seg=14, loc=(x + s * w * .30, yy + rng.normal() * .02, .0))
    # the front of the stage
    bl.bevel_box('apron', (floor_w, .14, 1.30), M.plain('t_apron_plain', srgb('#1b1613'), .85, spec=.2, bump_s=.12, scale=3) if apron == 'plain' else m['apron'], .02, 3, loc=(0, y0 + .02, -.82))
    bl.bevel_box('lip', (floor_w + .1, .22, .11), m['trim'], .03, 4, loc=(0, y0 - .03, -.07))
    # columns of reels
    for s in (-1, 1):
        for k in range(9):
            e = bl.empty('col', (s * 1.90 + rng.normal() * .015, -1.35, k * .462)); e.rotation_euler = (math.radians(rng.normal() * .5), math.radians(rng.normal() * .5), rng.random() * 6)
            spool(m, k * 3 + (2 if s > 0 else 0), parent=e, r=.29 + .006 * rng.normal())
    # curtains: closed behind him, tied ones at the sides, a pelmet across the top
    velvet_curtain('back', -4.2, 4.2, 2.75, .0, 6.2, 6.2, .20, m['velvet'], 2, hem=.06)
    for s in (-1, 1):
        velvet_curtain('wing', s * 2.62 - .62, s * 2.62 + .62, -.35, .0, 6.2, 9.0, .16, m['velvet_d'], 5 + s, nx=260, hem=.05)
    for i in range(3):
        swag(-2.55 + 1.70 * i, -2.55 + 1.70 * (i + 1), -1.30, 4.78, .86, m['velvet'], m['gold'], i)
    # footlights: bottle-cap shells with a bulb in each, seen from behind
    cap = m['brass']; e = M.emit('foot', bl.kelvin(2700), foot_power)
    for i in range(9):
        x = -1.72 + .43 * i
        a = np.linspace(-78, 78, 25); V = []
        for k in range(8):
            f = k / 7; r = .150 * (1 - .30 * f * f); rip = 1 + .05 * np.cos(np.radians(a) * 14)
            V.append(np.stack([x + r * rip * np.sin(np.radians(a)), np.full(25, y0 - .02 + .11 * f ** 1.5 - .10), .01 + r * rip * np.cos(np.radians(a)) * 1.05], 1))
        V = np.concatenate(V); q = []
        for k in range(7):
            j = k * 25 + np.arange(24); q.append(np.stack([j, j + 1, j + 26, j + 25], 1))
        o = bl.make_mesh('shell', V, np.concatenate(q), cap); md = o.modifiers.new('s', 'SOLIDIFY'); md.thickness = .010
        bl.lathe('fb', [(.001, .10), (.030, .085), (.044, .05), (.030, .015), (.02, 0)][::-1], e, seg=24, loc=(x, y0 + .06, .0))
    return m


def tea_strainer_mic(m, top=(.48, -.75, 6.2), end=(.44, -.80, 2.42)):
    """A microphone lowered from above on a cord: a tea strainer ball in a brass ring."""
    bl.tube_mesh('cord', S.catmull([top, ((top[0] + end[0]) / 2 + .01, (top[1] + end[1]) / 2, (top[2] + end[2]) / 2), (end[0], end[1], end[2] + .30)], 12), .014, M.felt('mcord', srgb('#2a1a14'), scale=3), seg=12)
    bl.lathe('mcap', [(.001, .33), (.03, .32), (.05, .25), (.11, .19), (.12, .15), (.001, .15)][::-1], m['brass'], seg=48, loc=end)
    V, r = [], .165
    for k in range(1, 12):                                               # the mesh ball: hoops both ways
        a = np.pi * k / 12; ring = [(end[0] + r * np.sin(a) * np.cos(t), end[1] + r * np.sin(a) * np.sin(t), end[2] + r * np.cos(a)) for t in np.linspace(0, 2 * np.pi, 48, endpoint=False)]
        bl.tube_mesh('mw', ring, .0048, m['thimble'], seg=6, closed=True)
    for k in range(14):
        b = np.pi * k / 14; ring = [(end[0] + r * np.sin(t) * np.cos(b), end[1] + r * np.sin(t) * np.sin(b), end[2] + r * np.cos(t)) for t in np.linspace(0, 2 * np.pi, 60, endpoint=False)]
        bl.tube_mesh('mw', ring, .0048, m['thimble'], seg=6, closed=True)
    ring = [(end[0] + (r + .012) * np.cos(t), end[1] + (r + .012) * np.sin(t), end[2]) for t in np.linspace(0, 2 * np.pi, 60, endpoint=False)]
    bl.tube_mesh('mr', ring, .020, m['brass'], seg=14, closed=True); _ = V


def sewing_table(m, z=-1.42, y0=-12, y1=-2.2):
    """What the theatre stands on: a dark table, a tape measure, pins, buttons. The near things say how small all this is."""
    bl.bevel_box('table', (14, y1 - y0 + 8, .2), m['table'], .03, 2, loc=(0, (y0 + y1) / 2 + 2.0, z - .10))


def tape_measure(m, path, width=.34, z_tilt=0.0):
    """A yellow tailor's tape winding past, numbers and ticks printed on it."""
    from PIL import Image, ImageDraw, ImageFont
    W_, H_ = 2048, 128; im = Image.new('RGB', (W_, H_), (236, 190, 62)); d = ImageDraw.Draw(im); f = ImageFont.truetype('fonts/BarlowCondensed-Bold.ttf', 62)
    for i in range(0, 161):
        x = i * W_ / 160; L = 46 if i % 10 == 0 else (34 if i % 5 == 0 else 20); d.line((x, 0, x, L), fill=(38, 26, 18), width=4 if i % 10 == 0 else 3); d.line((x, H_, x, H_ - L * .5), fill=(150, 40, 30), width=2)
        if i % 10 == 0: d.text((x + 8, 44), str(i // 10 + 23), fill=(38, 26, 18), font=f)
    img = M.image_np('tape', (np.asarray(im, np.float32) / 255) ** 2.2)
    mt, t = M.new('tape'); ti = M.nd(t, 'ShaderNodeTexImage', {0: M.attr(t, 'uv2', 'Vector')}); ti.image = img; ti.extension = 'REPEAT'
    M.out(t, M.principled(t, color=ti.outputs[0], rough=.42, spec=.4, coat=.15, normal=M.bump(t, M.noise(t, M.coord(t), 60, 3, .6), .15, .004)))
    P = S.catmull(path, 24); n = len(P); T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); up = np.array([0, 0, 1.0]); side = np.cross(T, up); side /= np.linalg.norm(side, axis=1, keepdims=True)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); V, uv = [], []
    for k in range(5):
        f = k / 4 - .5; V.append(P + side * f * width + np.array([0, 0, 1]) * (.02 * (1 - 4 * f * f))); uv.append(np.stack([L / (width * 16), np.full(n, k / 4)], 1))
    q = []
    for k in range(4):
        a = k * n + np.arange(n - 1); q.append(np.stack([a, a + 1, a + 1 + n, a + n], 1))
    o = bl.make_mesh('tape', np.concatenate(V), np.concatenate(q), mt, uv=np.concatenate(uv)); md = o.modifiers.new('s', 'SOLIDIFY'); md.thickness = .012
    return o


def button(loc, r, color, rot=(0, 0, 0), holes=4):
    m = M.plain('btn' + color, srgb(color), .22, coat=.7, sss=.15)
    f = S.scale3(S.sphere((0, 0, 0), r), (1, 1, .22)); f = S.sub(f, S.scale3(S.sphere((0, 0, r * 1.5), r * 1.55), (1, 1, .30)), k=.02)
    for k in range(holes):
        a = k * 2 * np.pi / holes + .4; f = S.sub(f, S.cone((r * .22 * np.cos(a), r * .22 * np.sin(a), -r), (r * .22 * np.cos(a), r * .22 * np.sin(a), r), r * .085), k=.01)
    o = bl.sculpt('button', f, (-r * 1.1, -r * 1.1, -r * .4), (r * 1.1, r * 1.1, r * .4), r / 34, m); return bl.place(o, loc, rot)


def pin(loc, length=1.0, color='#d94436', tilt=(20, 10)):
    root = bl.empty('pin', loc, (tilt[0], tilt[1], 0))
    b = bl.tube_mesh('pinw', [(0, 0, 0), (0, 0, length / 2), (0, 0, length)], .010, M.metal('pinm', (.8, .8, .8), .15), seg=10); b.parent = root
    s = bl.sculpt('pinh', S.sphere((0, 0, length), .085), (-.1, -.1, length - .1), (.1, .1, length + .1), .008, M.plain('ph' + color, srgb(color), .10, coat=1.0)); s.parent = root
    return root


def painted_letters(text, size, mat, parent, y, z, spacing=1.0, jitter=1.0, seed=0, font='fonts/BarlowCondensed-Bold.ttf', maxw=None, depth=.006, bevel=.002, offset=0.0):
    """Letters painted by hand, one by one."""
    from PIL import ImageFont
    rng = np.random.default_rng(seed); f = ImageFont.truetype(font, 200); wd = [f.getlength(c) / 200 * size * spacing for c in text]; tot = sum(wd); k = 1.0
    if maxw and tot > maxw: k = maxw / tot
    x = -tot * k / 2
    for c, w in zip(text, wd):
        if c != ' ':
            o = bl.text('lt', c, font, size * rng.uniform(.97, 1.03), mat, depth, bevel); o.data.offset = offset; o.parent = parent; o.location = (x + w * k / 2, y, z + rng.normal() * size * .015 * jitter); o.rotation_euler = (math.radians(90), math.radians(rng.normal() * 1.6 * jitter), 0); o.scale = (k, 1, 1)
        x += w * k


def name_chair(mats, name, paint, board, ink, seed=0, power=0, w=.62, foot=-.78, textw=.80):
    """The machines' chairs: the same family as yours, a plain painted board on the back."""
    sub = dict(mats); sub['chairpaint'] = painted_wood('nc_' + name, srgb(paint), wear=.7, scale=2.4)
    lines = name.split('|'); root = chair(sub, sign=False, foot=foot); rng = np.random.default_rng(seed); h = .20 if len(lines) == 1 else .30; name = name.replace('|', ' ')
    P = np.array([(-w / 2, -h / 2), (w / 2, -h / 2 - .006), (w / 2 + .005, h / 2), (-w / 2 - .004, h / 2 + .005)]); L = np.vstack([P[i] + (P[(i + 1) % 4] - P[i]) * f for i in range(4) for f in np.linspace(0, 1, 14, endpoint=False)]).reshape(-1, 2) + rng.normal(size=(56, 2)) * .0016
    b = bl.empty('nb', (0, -.275, .545), (5, rng.normal() * 1.0, 0)); b.parent = root
    o = bl.extrude_poly('nboard', L, .034, painted_wood('nb_' + name, srgb(board), wear=.5, scale=3), .006, 3); o.parent = b
    ik = M.plain('nbi_' + name, srgb(ink), .5, bump_s=.2, scale=4)
    for k, l in enumerate(lines):
        painted_letters(l, .165 if len(lines) == 1 else .140, ik, b, -.020, (.068 if k == 0 else -.068) if len(lines) == 2 else 0, seed=seed + k, maxw=w * textw)
    # a couple of old books on the seat, so a small judge can see over
    for k, (bw, bd, bh, col) in enumerate(((.50, .40, .105, '#5b2a20'), (.46, .37, .085, '#24424a'), (.42, .34, .075, '#8a6a2c'))):
        o = bl.bevel_box('bk', (bw, bd, bh), painted_wood('bk%s%d' % (name, k), srgb(col), wear=.3, scale=3), .014, 3, loc=(rng.normal() * .012, .02, .010 + (.0, .105, .190)[k] + bh / 2), rot=(0, 0, rng.normal() * 5)); o.parent = root
    return root


def easel(m, loc, lines, w=.92, h=.70, yaw=0, card='#f1e4c6', ink='#7d1a14', size=.19):
    """The card that names the act, on a small wooden easel."""
    root = bl.empty('easel', loc, (0, 0, yaw)); wd = m['birch']
    for a, b_ in (((-.36, .0, .02), (-.10, .10, 1.24)), ((.36, .0, .02), (.10, .10, 1.24)), ((0, .55, .02), (0, .14, 1.16))):
        o = bl.tube_mesh('el', [a, tuple((np.array(a) + np.array(b_)) / 2), b_], .026, wd, seg=14); o.parent = root
    o = bl.bevel_box('eshelf', (.86, .10, .045), wd, .01, 3, loc=(0, .0, .40)); o.parent = root
    c = bl.empty('card', (0, -.005, .43 + h / 2), (-7, 1.2, 0)); c.parent = root
    P = rr(w, h, .02); o = bl.extrude_poly('ecard', P, .030, painted_wood('ecard', srgb(card), wear=.07, scale=2), .006, 3); o.parent = c
    for ins, col in ((.045, ink),):
        Q = [(x * (w - 2 * ins) / w, -.018, z * (h - 2 * ins) / h) for x, z in P]; t = bl.tube_mesh('eborder', Q, .006, M.plain('ebd', srgb(col), .5), seg=6, closed=True); t.parent = c
    mt = M.plain('eink', srgb(ink), .5, bump_s=.2, scale=4); n = len(lines); st = (h - .14) / n
    for i, l in enumerate(lines):
        painted_letters(l, size, mt, c, -.018, (n - 1) / 2 * st - i * st, seed=20 + i, maxw=w * .82)
    return root


def rr(w, h, r, n=8):
    out = []
    for qx, qz, a0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
        for a in np.radians(np.linspace(a0, a0 + 90, n)): out.append((qx * (w / 2 - r) + r * np.cos(a), qz * (h / 2 - r) + r * np.sin(a)))
    return np.array(out)


def cheval(m, loc, look_from, look_at, w=1.0, z0=.15, z1=2.8, power=11, bulb_gap=.30, bevel=0.0, spots=False, glare=0.0):
    """A full-length dressing mirror, round at the top, bulbs all the way up: turned so that look_from sees look_at in it."""
    p = np.array(loc, float); c, h = np.array(look_from, float), np.array(look_at, float); c[2] = h[2] = p[2]; n = (c - p) / np.linalg.norm(c - p) + (h - p) / np.linalg.norm(h - p); n[2] = 0; n /= np.linalg.norm(n)
    root = bl.empty('cheval', tuple(p)); root.rotation_euler = (0, 0, math.atan2(n[0], -n[1])); hw = w / 2; zc = z1 - hw
    arch = [(hw, z0)] + [(hw * math.cos(a), zc + hw * math.sin(a)) for a in np.linspace(0, math.pi, 40)] + [(-hw, z0)]; arch = np.array(arch)
    mir, t = M.new('cheval_g')
    if spots:
        co = M.coord(t); vo = M.nd(t, 'ShaderNodeTexVoronoi', {'Vector': co, 'Scale': 17.0}, feature='F1'); sp = M.nd(t, 'ShaderNodeSeparateXYZ', {0: co}); ed = M.maprange(t, M.mth(t, 'ABSOLUTE', sp.outputs[0]), hw * .70, hw * .98)
        sk = M.mth(t, 'MULTIPLY', M.mth(t, 'MULTIPLY', M.maprange(t, vo.outputs['Distance'], .16, .05), M.maprange(t, M.nd(t, 'ShaderNodeSeparateColor', {0: vo.outputs['Color']}).outputs[0], .55, .75)), ed); M.out(t, M.principled(t, color=M.mixc(t, sk.outputs[0], (.93, .93, .93), (.10, .08, .06)), metal=1.0, rough=M.maprange(t, sk, 0, 1, .008, .35)))
    else: M.out(t, M.principled(t, color=(.93, .93, .93), metal=1.0, rough=.008))
    if bevel:
        c_ = np.array([0, zc]); inn = np.array([(x * (hw - bevel) / hw, z0 + bevel if z <= z0 + 1e-6 else (zc + (z - zc) * (hw - bevel) / hw if z > zc else z)) for x, z in arch]); n_ = len(arch); V = np.concatenate([np.stack([arch[:, 0], np.full(n_, .0055), arch[:, 1]], 1), np.stack([inn[:, 0], np.zeros(n_), inn[:, 1]], 1)]); i_ = np.arange(n_); j_ = (i_ + 1) % n_
        bv = bl.make_mesh('cglass_b', V, np.stack([i_, j_, j_ + n_, i_ + n_], 1), mir, smooth=False); bv.parent = root; garch = inn; _ = c_
    else: garch = arch
    g = bl.make_mesh('cglass', np.stack([garch[:, 0], np.zeros(len(garch)), garch[:, 1]], 1), np.array([[0, i, i + 1] for i in range(1, len(garch) - 1)]), mir, smooth=False); g.parent = root
    if glare:                                                            # stage light lying across the glass: two soft slanting bands
        gm, gt = M.new('cglare'); gc = M.coord(gt); gs = M.nd(gt, 'ShaderNodeSeparateXYZ', {0: gc}); v_ = M.mth(gt, 'ADD', M.mth(gt, 'MULTIPLY', gs.outputs[0], .86), M.mth(gt, 'MULTIPLY', gs.outputs[2], -.50))
        bands = [M.mth(gt, 'MULTIPLY', M.maprange(gt, v_, a_, a_ + .05), M.maprange(gt, v_, b_, b_ - .05)) for a_, b_ in ((-1.62, -1.30), (-1.22, -1.13), (-.62, -.40))]
        al = M.mth(gt, 'MULTIPLY', M.mth(gt, 'ADD', M.mth(gt, 'ADD', bands[0], bands[1]), M.mth(gt, 'MULTIPLY', bands[2], .55)), glare); em = M.nd(gt, 'ShaderNodeEmission', {'Color': (1.0, .90, .78, 1), 'Strength': al}); ad = M.nd(gt, 'ShaderNodeAddShader', {}); gt.links.new(M.nd(gt, 'ShaderNodeBsdfTransparent', {}).outputs[0], ad.inputs[0]); gt.links.new(em.outputs[0], ad.inputs[1]); M.out(gt, ad)
        gp = bl.make_mesh('cglare_p', np.stack([garch[:, 0], np.full(len(garch), -.004), garch[:, 1]], 1), np.array([[0, i, i + 1] for i in range(1, len(garch) - 1)]), gm, smooth=False); gp.parent = root; gp.visible_shadow = False; gp.visible_diffuse = False
    P = [(x, -.015, z) for x, z in arch]; L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(np.array(P), axis=0), axis=1))]); Pd = np.stack([np.interp(np.linspace(0, L[-1], 220), L, np.array(P)[:, k]) for k in range(3)], 1)
    wd = painted_wood('cheval_w', srgb('#6b1c17'), wood=(.42, .25, .10), wear=.45, scale=1.6); o = bl.tube_mesh('cframe', Pd, .062, wd, seg=20); o.parent = root
    o = bl.tube_mesh('cframe_b', [(hw + .02, -.015, z0), (0, -.015, z0 - .01), (-hw - .02, -.015, z0)], .062, wd, seg=20); o.parent = root
    b = bl.make_mesh('cback', np.stack([arch[:, 0], np.full(len(arch), .05), arch[:, 1]], 1), np.array([[0, i, i + 1] for i in range(1, len(arch) - 1)]), wd, smooth=False); b.parent = root
    e = M.emit('cbulb', bl.kelvin(2800), power); k = int(L[-1] / bulb_gap)
    for i in range(k + 1 if power > 0 else 0):
        s = L[-1] * i / k; q = [np.interp(s, L, np.array(P)[:, j]) for j in range(3)]
        bb = bl.lathe('cb', [(.001, .060), (.026, .052), (.042, .020), (.034, -.015), (.001, -.03)][::-1], e, seg=24); bb.rotation_euler = (math.radians(90), 0, 0); bb.location = (q[0], q[1] - .075, q[2]); bb.parent = root
    for s in (-1, 1):
        o = bl.tube_mesh('cfoot', S.catmull([(s * (hw + .02), -.34, .03), (s * (hw + .02), -.10, .10), (s * (hw + .02), .16, .10), (s * (hw + .02), .38, .03)], 8), .040, wd, seg=14); o.parent = root
        o = bl.tube_mesh('cpost', [(s * (hw + .02), .0, .08), (s * (hw + .02), .0, z0 * .6), (s * (hw + .02), .0, z0 + .05)], .050, wd, seg=14); o.parent = root
    return root


def cutting_mat(name='mat'):
    """The sewing table's green mat: a faint grid, worn smooth."""
    m, t = M.new(name); co = M.coord(t); sp = M.nd(t, 'ShaderNodeSeparateXYZ', {0: co})

    def line(v, k, w): return M.mth(t, 'LESS_THAN', M.mth(t, 'ABSOLUTE', M.mth(t, 'SUBTRACT', M.mth(t, 'FRACT', M.mth(t, 'MULTIPLY', v, k)), .5)), w)
    g = M.mth(t, 'MAXIMUM', line(sp.outputs[0], 1.6, .012), line(sp.outputs[1], 1.6, .012)); g2 = M.mth(t, 'MAXIMUM', line(sp.outputs[0], 8, .03), line(sp.outputs[1], 8, .03))
    f = M.mth(t, 'ADD', M.mth(t, 'MULTIPLY', g, .50), M.mth(t, 'MULTIPLY', g2, .10), clamp=True); n = M.noise(t, co, 3, 4, .6)
    base = M.mixc(t, f, M.mixc(t, n.outputs[0], srgb('#0c2a2a'), srgb('#14403c')), srgb('#b9c9b0')); M.out(t, M.principled(t, color=base, rough=M.maprange(t, n.outputs[0], .3, .7, .50, .72), spec=.3, normal=M.bump(t, M.noise(t, co, 120, 3, .7), .12, .003))); return m
