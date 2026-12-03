# Direction 1's judges: perfect gadgets in hand-made clothes. Each builder returns (root, head): both face -Y;
# the head turns on its own. Units match the contestant (about 3.4 tall); a judge's head is about half a unit wide.
import numpy as np, bpy, math
from mathutils import Matrix, Vector
from jl import bl, sdf as S, mats as M, garment as G, faces, wool as W
from jl.sdf import srgb, v3

GOLD = (.86, .66, .40)


def mats():
    m = {}
    m['black'] = M.glossblack('j_black')
    m['alu'] = M.metal('j_alu', (.62, .63, .66), .22, .10, 1.0, brushed=True)
    m['gold'] = M.metal('j_gold', GOLD, .16, .06)
    m['chrome'] = M.metal('j_chrome', (.85, .86, .88), .06, .05)
    m['white'] = M.plain('j_white', srgb('#bfe6d4'), .12, coat=1.0)
    m['foam'] = M.plain('j_foam', (.012, .012, .014), .95, sheen=.5, bump_s=.9, scale=3)
    m['leather'] = tartan('j_tartan')
    m['collar'] = M.felt('j_collar', srgb('#24222c'), scale=2)
    m['zip'] = M.metal('j_zip', (.72, .70, .66), .25)
    m['cord'] = M.felt('j_cord', srgb('#c8382f'), scale=3)
    m['felt_mint'] = M.felt('j_mint', srgb('#6fc9b4'), scale=1.4)
    m['felt_cream'] = M.felt('j_cream', srgb('#eee6d4'), scale=1.4)
    m['thread'] = M.plain('j_thread', srgb('#e6dcc6'), .8, sheen=.4)
    m['wood'] = M.wood('j_wood', scale=2.2, axis='Z', rough=.35)
    pg = M.image_np('contract', faces.contract(1024, 1024, 3))
    m['paper'] = M.paper('j_paper', srgb('#ece2cf'), pg, trans=.12)
    pg2 = M.image_np('contract2', .55 + .45 * faces.contract(1024, 1024, 3)); m['paper2'] = M.paper('j_paper2', srgb('#d9cdb6'), pg2, trans=.08)
    m['edge'] = M.plain('j_edge', srgb('#d9cdb2'), .8)
    return m


def tartan(name, base='#2a2832', mid='#54202a', line='#a8332b', thin='#d6c08a'):
    """A dark punk tartan, woven: bands both ways, a red line, a thin straw line."""
    m, t = M.new(name); co = M.coord(t); sp = M.nd(t, 'ShaderNodeSeparateXYZ', {0: co})

    def band(v, per, lo, hi):
        f = M.mth(t, 'FRACT', M.mth(t, 'ADD', M.mth(t, 'MULTIPLY', v, per), 100.0)); return M.mth(t, 'MULTIPLY', M.mth(t, 'GREATER_THAN', f, lo), M.mth(t, 'LESS_THAN', f, hi))
    u = M.mth(t, 'ADD', sp.outputs[0], M.mth(t, 'MULTIPLY', sp.outputs[1], .35)); v = sp.outputs[2]; P = 5.4
    b = M.mth(t, 'MULTIPLY', M.mth(t, 'ADD', band(u, P, .0, .42), band(v, P, .0, .42)), .5)
    r = M.mth(t, 'MAXIMUM', band(u, P, .62, .70), band(v, P, .62, .70)); w = M.mth(t, 'MAXIMUM', band(u, P, .20, .225), band(v, P, .20, .225))
    c = M.mixc(t, b, srgb(base), srgb(mid)); c = M.mixc(t, M.mth(t, 'MULTIPLY', r, .75), c, srgb(line)); c = M.mixc(t, M.mth(t, 'MULTIPLY', w, .55), c, srgb(thin))
    n = M.noise(t, co, 160, 3, .7); M.out(t, M.principled(t, color=c, rough=.82, spec=.15, sheen=.25, normal=M.bump(t, n, .35, .004))); return m


def rrect(w, h, r, n=10, cx=0.0, cz=0.0):
    out = []
    for qx, qz, a0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
        for a in np.radians(np.linspace(a0, a0 + 90, n)):
            out.append((cx + qx * (w / 2 - r) + r * np.cos(a), cz + qz * (h / 2 - r) + r * np.sin(a)))
    return np.array(out)


def panel(name, poly, depth, mat, bevel, parent, y=0.0, seg=6):
    o = bl.extrude_poly(name, poly, depth, mat, bevel, seg); o.location = (0, y, 0); o.parent = parent; return o


def screen(name, poly, img, y, parent, strength=4.0, dome=.0, rough=.05):
    """A lit face behind glass: a flat (or slightly domed) piece with the outline poly (x, z), picture mapped over its box."""
    P = np.asarray(poly, float); lo, hi = P.min(0), P.max(0); c = (lo + hi) / 2; n = len(P); rings = 14
    V, uv = [], []
    for i in range(rings + 1):
        f = i / rings; q = c + (P - c) * f
        yy = y - dome * (1 - f * f)
        V.append(np.stack([q[:, 0], np.full(n, 0) + yy, q[:, 1]], 1)); uv.append((q - lo) / (hi - lo))
    Q = []
    for i in range(rings):
        a = i * n + np.arange(n); b = i * n + (np.arange(n) + 1) % n
        Q.append(np.stack([a, a + n, b + n, b], 1))
    im = M.image_np(name, img)
    ob = bl.make_mesh(name, np.concatenate(V), np.concatenate(Q), M.screen('m_' + name, im, strength, rough=rough), uv=np.concatenate(uv))
    ob.parent = parent; return ob


def curl(mat, length, r, turns=2.4, parent=None, loc=(0, 0, 0), R=None, seed=0, thick=.0035, tight=.66):
    """A roll of contract paper: axis along local X."""
    rng = np.random.default_rng(seed); nt, nu = 72, 7
    t = np.linspace(0, 1, nt); th = 2 * np.pi * turns * t + rng.random() * 6.28; rr = r * (1 - tight * t) * (1 + .02 * np.sin(th * 1.7))
    u = np.linspace(-.5, .5, nu) * length
    arc = np.concatenate([[0], np.cumsum(np.hypot(np.diff(rr * np.cos(th)), np.diff(rr * np.sin(th))))])
    V, uv = [], []
    for k in range(nu):
        sk = 1 + .05 * np.cos(k / (nu - 1) * np.pi * 2) * rng.random()
        V.append(np.stack([np.full(nt, u[k]) + .015 * np.sin(th) * rng.random() * .3, rr * sk * np.cos(th), rr * sk * np.sin(th)], 1))
        uv.append(np.stack([np.full(nt, u[k]) * 1.6 + seed * .13, arc * 1.6], 1))
    Q = []
    for k in range(nu - 1):
        a = k * nt + np.arange(nt - 1); Q.append(np.stack([a, a + 1, a + 1 + nt, a + nt], 1))
    o = bl.make_mesh('curl', np.concatenate(V), np.concatenate(Q), mat, uv=np.concatenate(uv))
    md = o.modifiers.new('s', 'SOLIDIFY'); md.thickness = thick
    o.location = loc
    if R is not None:
        o.rotation_euler = Matrix(R.tolist()).to_euler()
    if parent: o.parent = parent
    return o


def pleats(name, mat, r0, r1, z0, z1, n, amp, a0=0, a1=360, parent=None, flat=1.0, uvs=1.5, nz=16, droop=0.0, power=1.0, amp0=.25):
    """Accordion-folded paper round an axis (a gown, a ruff, a fan)."""
    full = abs(a1 - a0) >= 360; m = n * 8
    a = np.radians(np.linspace(a0, a1, m, endpoint=not full)); tri = np.abs(((np.arange(m) / 8) % 1) * 2 - 1) * 2 - 1
    V, uv = [], []
    for k in range(nz + 1):
        f = k / nz; r = r0 + (r1 - r0) * f ** power; z = z0 + (z1 - z0) * f
        rr = r + amp * tri * (amp0 + (1 - amp0) * f)
        V.append(np.stack([rr * np.cos(a), rr * np.sin(a) * flat, np.full(m, z) - droop * f * f + .01 * np.sin(a * 5 + 1) * f], 1))
        uv.append(np.stack([np.arange(m) / m * 2 * np.pi * r1 * uvs, np.full(m, f * np.hypot(r1 - r0, z1 - z0) * uvs)], 1))
    Q = []
    for k in range(nz):
        i = k * m + np.arange(m if full else m - 1); j = k * m + (np.arange(m if full else m - 1) + 1) % m
        Q.append(np.stack([i, j, j + m, i + m], 1))
    o = bl.make_mesh(name, np.concatenate(V), np.concatenate(Q), mat, uv=np.concatenate(uv), smooth=False)
    md = o.modifiers.new('s', 'SOLIDIFY'); md.thickness = .006
    if parent: o.parent = parent
    return o


def rod(a, b, r, mat, parent):
    o = bl.tube_mesh('rod', [a, tuple((np.array(a) + np.array(b)) / 2), b], r, mat, seg=20); o.parent = parent; return o


def gooseneck(pts, r, mat, parent, ribs=True):
    P = S.catmull(pts, 14); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    s = np.linspace(0, L[-1], max(int(L[-1] / .006), 20)); Q = np.stack([np.interp(s, L, P[:, k]) for k in range(3)], 1)
    rr = r * (1 + (.10 * np.sin(s / .030 * 2 * np.pi) if ribs else 0)); o = bl.tube_mesh('neck', Q, rr, mat, seg=24); o.parent = parent; return o


# ------------------------------------------------------------------------------------------------ CLAUSE
def clause(m, e='polite', amp=.15, turn=0.0, tilt=(0, 0), strength=3.6, gown=True, seed=1, foot=0.0, tick=True):
    root = bl.empty('clause'); head = bl.empty('clause_head', (0, 0, .02)); head.parent = root
    w, h = .50, .66
    panel('c_body', rrect(w, h, .085), .085, m['gold'], .020, head, 0)
    panel('c_front', rrect(w - .030, h - .030, .072), .030, m['black'], .010, head, -.030)
    screen('clause_face', rrect(w - .060, h - .060, .060), faces.clause(e, amp), -.0478, head, strength)
    panel('c_back', rrect(w - .04, h - .04, .07), .02, m['black'], .006, head, .036)
    rng = np.random.default_rng(seed)
    # the wig: a mane of paper rolls, spiral ends to the front, two thick; small rolls fill the crown and the back
    def mane(n, hw, top, bot, rc, r0, r1, y, ln, sd):
        """n rolls spaced evenly up one side, over the rounded top and down the other."""
        path = [(-hw, z_) for z_ in np.linspace(bot, top - rc, 30)] + [(-hw + rc - rc * math.cos(a_), top - rc + rc * math.sin(a_)) for a_ in np.linspace(0, math.pi / 2, 12)] + [(x_, top) for x_ in np.linspace(-hw + rc, hw - rc, 20)] + [(hw - rc + rc * math.sin(a_), top - rc + rc * math.cos(a_)) for a_ in np.linspace(0, math.pi / 2, 12)] + [(hw, z_) for z_ in np.linspace(top - rc, bot, 30)]
        P = np.array(path); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        for i in range(n):
            s_ = L[-1] * i / (n - 1); x, z = np.interp(s_, L, P[:, 0]), np.interp(s_, L, P[:, 1]); low = np.clip((.15 - z) / .55, 0, 1); rad = r0 + (r1 - r0) * low
            curl(m['paper'], ln, rad * rng.uniform(.95, 1.06), 2.8, head, (x + np.sign(x) * .030 * low + rng.normal() * .004, y + rng.normal() * .006, z + rng.normal() * .004), S.euler(0, rng.normal() * 5, 90 + rng.normal() * 5) @ S.euler(rng.normal() * 40, 0, 0), seed=sd + i)
    mane(19, .298, .378, -.400, .12, .066, .084, .000, .150, seed * 100)
    mane(9, .240, .430, .300, .12, .058, .058, .110, .110, seed * 200)
    for row, (y, z) in enumerate(((.045, .425), (.120, .400), (.165, .310), (.175, .200), (.170, .085), (.160, -.035), (.150, -.155), (.135, -.275))):
        for i in range(4):
            x = (i - 1.5) * .118; curl(m['paper'], .120, .055 * rng.uniform(.92, 1.08), 2.2, head, (x, y, z + rng.normal() * .006), S.euler(0, rng.normal() * 5, rng.normal() * 5), seed=seed * 300 + row * 9 + i)
    # under the chin: a fan of folded paper, and the footnotes running along a strip
    fan = pleats('c_fan', m['paper2'], .030, .235, 0, 0, 13, .030, 198, 342, head, 1.0, 2.0, nz=8); fan.rotation_euler = (math.radians(90), 0, 0); fan.location = (0, -.030, -.425)
    tk = bl.empty('tick', (0, -.082, -.385)); tk.parent = head; tk.rotation_euler = (math.radians(-8), 0, 0)
    if tick: panel('c_tick', rrect(.43, .112, .03), .035, m['black'], .012, tk, 0); screen('clause_tick', rrect(.40, .090, .02), faces.ticker('*probably', w=512, h=116, center=True), -.0185, tk, 2.2)
    if gown:
        pleats('c_gown', m['paper2'], .105, .410, -.432, -1.25, 34, .034, 0, 360, root, .80, 1.3, nz=26, power=.75)
        pleats('c_cape', m['paper'], .070, .285, -.452, -.720, 26, .026, 0, 360, root, .80, 1.5, nz=14, power=.55)
        rod((0, .03, -.55), (0, .03, -.28), .045, m['gold'], root)
    head.rotation_euler = (math.radians(tilt[0]), math.radians(tilt[1]), math.radians(turn))
    return root, head


# ------------------------------------------------------------------------------------------------ CHATTY
def chatty(m, e='hype', amp=.15, turn=0.0, tilt=(0, 0), strength=3.6, seed=2, tail=-1, nk=(0, 0, 0)):
    root = bl.empty('chatty'); head = bl.empty('chatty_head', (0, 0, .03)); head.parent = root
    w, h = .64, .47
    f = S.box((0, 0, 0), (w / 2, .085, h / 2), .085)
    f = S.inter(f, lambda P: G.polydist(P[:, [0, 2]].astype(float), rrect(w, h, .165)).astype(np.float32), k=.05)
    tl = S.tube([(tail * .15, 0, -.15), (tail * .21, 0, -.23), (tail * .285, 0, -.295), (tail * .335, 0, -.315)], [.100, .070, .030, .009], k=.02)
    f = S.union(f, S.scale3(tl, (1, .8, 1)), k=.06)
    f = S.sub(f, S.inter(S.box((0, -.10, 0), (w / 2 - .050, .030, h / 2 - .050), .02), lambda P: G.polydist(P[:, [0, 2]].astype(float), rrect(w - .10, h - .10, .125)).astype(np.float32), k=.01), k=.012)
    o = bl.sculpt('ch_shell', f, (-.45, -.2, -.45), (.45, .2, .35), .0085, m['white']); o.parent = head
    panel('ch_glass', rrect(w - .106, h - .106, .12), .02, m['black'], .004, head, -.070)
    screen('chatty_face', rrect(w - .112, h - .112, .118), faces.chatty(e, amp), -.0815, head, strength, dome=.010)
    # headset
    th = np.radians(np.linspace(4, 176, 110)); band = [(.372 * np.cos(a), .01, .02 + .312 * np.sin(a)) for a in th]
    b = bl.tube_mesh('ch_band', band, .022, m['black'], seg=30, squash=1.7); b.parent = head
    pad = [(.352 * np.cos(a), .01, .02 + .290 * np.sin(a)) for a in np.radians(np.linspace(52, 128, 70))]
    b = bl.tube_mesh('ch_pad', pad, .021 * np.sin(np.linspace(.18, np.pi - .18, 70)) ** .35, m['foam'], seg=32, squash=1.9); b.parent = head
    for s in (-1, 1):
        for nm, prof, mt in (('ch_cup', [(.001, .070), (.060, .072), (.104, .055), (.112, .030), (.104, .004), (.085, -.004), (.001, -.004)], 'foam'),
                             ('ch_cap', [(.001, .095), (.048, .094), (.074, .082), (.080, .064), (.001, .060)], 'black'),
                             ('ch_ring', [(.074, .084), (.082, .088), (.086, .078), (.080, .070)], 'chrome')):
            c = bl.lathe(nm, S.catmull([(a_, b_, 0) for a_, b_ in prof[::-1]], 6)[:, :2].clip(.001, None) if nm != 'ch_ring' and False else prof[::-1], m[mt], seg=120, loc=(s * .318, .005, .0)); md_ = c.modifiers.new('sub', 'SUBSURF'); md_.levels = md_.render_levels = 2; c.rotation_euler = (0, math.radians(90 * s), 0); c.parent = head
    bs = -1
    boom = S.catmull([(bs * .395, -.02, -.02), (bs * .405, -.13, -.13), (bs * .330, -.235, -.235), (bs * .185, -.275, -.262)], 12)
    b = bl.tube_mesh('ch_boom', boom, .010, m['black'], seg=12); b.parent = head
    mic = bl.sculpt('ch_mic', S.ellip((-.150, -.275, -.262), (.058, .046, .046)), (-.3, -.4, -.4), (0, -.15, -.15), .006, m['foam'], disp=lambda P, N: S.vnoise(P * 70, 3) * .004); mic.parent = head
    # tracksuit: a soft felt body, zip, collar, bands, pockets with the sleeves tucked in
    body = S.union(S.ellip((0, 0, -.62), (.300, .215, .240)), S.ellip((0, 0, -.96), (.285, .215, .30)), k=.18)
    ob = bl.sculpt('ch_body', S.inter(body, S.halfspace((0, 0, -1), 1.20), k=.02), (-.5, -.4, -1.35), (.5, .4, -.3), .011, m['felt_mint'], disp=lambda P, N: S.fbm(P * 4, 3, 4) * .012 + .008 * np.sin(P[:, 2] * 40 + 3 * S.vnoise(P * 3, 2)) * np.exp(-((P[:, 2] + .85) / .10) ** 2)); ob.parent = root
    for s in (-1, 1):
        L = G.Limb([(s * .235, .01, -.50), (s * .365, -.03, -.68), (s * .330, -.13, -.88), (s * .175, -.215, -.945)], [.098, .098, .090, .080], smooth=8, k=.02)
        ef = G.elbow_folds(L, L.L[-1] * .55, np.array([-s * 1.0, 0, 0]), amp=.018, width=.12, n=4, seed=3)
        q = bl.sculpt('ch_sleeve', L.f, (-.6, -.45, -1.2), (.6, .3, -.3), .010, m['felt_mint'], disp=lambda P, N, ef=ef: ef(P, N) + S.fbm(P * 6, 2, 5) * .008); q.parent = root
    col = [(.150 * np.cos(a), .01 + .125 * np.sin(a), -.405) for a in np.linspace(0, 2 * np.pi, 60, endpoint=False)]
    q = bl.tube_mesh('ch_collar', col, .042, m['felt_cream'], seg=16, closed=True, squash=1.25); q.parent = root
    for i in range(58):
        q = bl.bevel_box('tooth', (.022, .010, .0078), m['zip'], .002, 2, loc=((.0075 if i % 2 else -.0075), -.2165 - .012 * np.sin(i / 58 * 3.1), -.455 - .0114 * i)); q.parent = root
    for s in (-1, 1):
        q = bl.tube_mesh('ziptape', [(s * .022, -.2125 - .012 * np.sin(f * 3.1), -.450 - .668 * f) for f in np.linspace(0, 1, 24)], .0055, m['felt_cream'], seg=8); q.parent = root
    gooseneck([(0, .0, -.46), (nk[0] * .4, .02 + nk[1] * .4, -.36 + nk[2] * .5), (-.02 + nk[0], .02 + nk[1], -.15 + nk[2])], .038, m['chrome'], root)
    t = bl.text('ch_coach', '', 'fonts/BarlowCondensed-Bold.ttf', .165, m['felt_cream'], .012, .003, rot=(90, 0, 180)); t.location = (0, .222, -.640); t.parent = root
    # whistle on a red cord
    for pts in ([(-.02, .165, -.372), (-.125, .115, -.362), (-.188, .00, -.370), (-.165, -.130, -.415), (-.150, -.238, -.56), (-.060, -.272, -.74), (.015, -.285, -.80)], [(.02, .165, -.372), (.125, .115, -.362), (.188, .00, -.370), (.165, -.130, -.415), (.152, -.238, -.56), (.085, -.272, -.74), (.015, -.285, -.80)]):
        q = bl.tube_mesh('cord', S.catmull(pts, 10), .0095, m['cord'], seg=10); q.parent = root
    wh = S.union(S.move(S.scale3(S.sphere((0, 0, 0), .052), (1, .75, 1)), (.030, -.285, -.860)), S.box((-.030, -.285, -.828), (.062, .026, .019), .012), k=.012)
    wh = S.sub(wh, S.box((.005, -.285, -.806), (.018, .05, .014), .004), k=.006)
    q = bl.sculpt('whistle', wh, (-.15, -.4, -.95), (.15, -.2, -.75), .004, m['gold']); q.parent = root
    head.rotation_euler = (math.radians(tilt[0]), math.radians(tilt[1]), math.radians(turn))
    return root, head


# ------------------------------------------------------------------------------------------------ GROCK
def grock(m, e='roast', amp=.2, turn=0.0, tilt=(0, 0), strength=4.0, seed=3, back='', crack=True, arms=(-1, 1)):
    root = bl.empty('grock'); head = bl.empty('grock_head', (0, 0, -.015)); head.parent = root
    a = .56
    q = bl.bevel_box('g_cube', (a, a, a), m['black'], .050, 6); q.parent = head
    q = bl.bevel_box('g_rim', (a - .055, .03, a - .055), m['alu'], .012, 3, loc=(0, -a / 2 + .001, 0)); q.parent = head
    screen('grock_face', rrect(a - .085, a - .085, .045), faces.grock(e, amp), -a / 2 - .016, head, strength, rough=.04)
    # cracks: thin raised splinters of glass catching the light, from one blow at the lower right
    rng = np.random.default_rng(11); hit = np.array([.205, -.205]); gm = M.plain('crack', (.20, .21, .23), .12, coat=1.0)
    for i in range(7 if crack else 0):
        an = math.radians((92, 109, 121, 138, 150, 163, 178)[i]); p = hit.copy(); pts = [p.copy()]; L = (.21, .08, .15, .10, .19, .07, .17)[i]
        for k in range(9):
            p = p + np.array([np.cos(an), np.sin(an)]) * L / 9; an += rng.normal() * .22
            p = np.clip(p, -(a - .10) / 2, (a - .10) / 2); pts.append(p.copy())
        q = bl.tube_mesh('crk', [(x, -a / 2 - .0178, z) for x, z in pts], np.linspace(.0019, .0005, 10), gm, seg=6); q.parent = head
    for r in ():
        an = np.linspace(0, 2 * np.pi, 10) + .3
        pts = [(hit[0] + r * (1 + .25 * np.sin(k * 2.3)) * np.cos(t), -a / 2 - .0185, hit[1] + r * (1 + .25 * np.sin(k * 2.3)) * np.sin(t)) for k, t in enumerate(an)]
        q = bl.tube_mesh('crk', [p for p in pts if abs(p[0]) < .23 and abs(p[2]) < .23], .0016, gm, seg=6); q.parent = head
    # speaker cones left and right
    cone = M.plain('g_cone', (.02, .02, .022), .55, bump_s=.2); dust = M.plain('g_dust', (.06, .06, .065), .25, coat=.6)
    for s in (-1, 1):
        for (zz, rr) in ((.08, .150), (-.155, .072)):
            for nm, pr, mt in (('g_spk', [(.001, -.030), (rr * .30, -.030), (rr * .74, .004), (rr * .80, .016), (rr * .92, .016), (rr, .006), (rr * 1.04, .012), (rr * 1.10, .006), (rr * 1.12, -.004)], cone),
                               ('g_cap', [(.001, .020), (rr * .18, .016), (rr * .30, -.004), (rr * .30, -.03)], dust),
                               ('g_ring', [(rr * 1.02, .004), (rr * 1.10, .016), (rr * 1.17, .008), (rr * 1.18, -.004)], m['alu'])):
                c = bl.lathe(nm, pr, mt, seg=64); c.rotation_euler = (0, math.radians(90 * s), 0); c.location = (s * (a / 2 + .004), .02, zz); c.parent = head
    # leather jacket: big shoulders, collar up, arms folded
    body = S.union(S.ellip((0, .02, -.56), (.420, .225, .200)), S.ellip((0, .01, -.92), (.330, .225, .34)), k=.16)
    for s in (-1, 1):
        body = S.union(body, S.sphere((s * .345, .02, -.50), .125), k=.10)
    body = S.inter(body, S.halfspace((0, 0, -1), 1.22), k=.03)
    jf = S.sub(body, S.inter(S.box((0, -.3, -.52), (.10, .25, .24), .02), lambda P: (np.abs(P[:, 0]) - np.maximum(.0, (P[:, 2] + .86) * .34)).astype(np.float32)), k=.02)

    def fold(P, N):
        return S.fbm(P * 4.0, 3, 7) * .014 + .012 * np.sin(P[:, 2] * 34 + 4 * S.vnoise(P * 2.5, 3)) * np.exp(-((P[:, 2] + .95) / .16) ** 2)
    ob = bl.sculpt('g_jacket', jf, (-.7, -.4, -1.35), (.7, .4, -.2), .011, m['leather'], disp=fold); ob.parent = root
    tee = bl.sculpt('g_tee', S.grow(body, -.03), (-.6, -.4, -1.3), (.6, .4, -.3), .02, M.felt('g_tee', srgb('#b9b4aa'), scale=2)); tee.parent = root
    for s in arms:                                                      # folded arms
        pts = [(s * .385, .02, -.50), (s * .475, -.05, -.73), (s * .330, -.262, -.815 + .03 * s), (s * .03, -.318, -.785 + .055 * s), (-s * .150, -.296, -.765 + .07 * s)]
        L = G.Limb(pts, [.118, .110, .097, .088, .082], smooth=8, k=.02); el = L.L[-1] * .40
        ef = G.elbow_folds(L, el, np.array([-s * .8, -.5, 0]), amp=.015, width=.16, n=4, seed=4 + s); sf = G.soft_folds(L, .005, seed=9 + s)
        q = bl.sculpt('g_sleeve', L.f, (-.75, -.55, -1.1), (.75, .3, -.3), .010, m['leather'], disp=lambda P, N, ef=ef, sf=sf: ef(P, N) + sf(P, N)); q.parent = root
        i = len(L.P) - 2; ring = [L.P[i] + (L.R[i] + .004) * (np.cos(t) * L.U[i] + np.sin(t) * L.W[i]) for t in np.linspace(0, 2 * np.pi, 36, endpoint=False)]
        q = bl.tube_mesh('g_cuff', ring, .016, m['leather'], seg=10, closed=True); q.parent = root
        e_ = np.array(L.P[-1]); T_ = e_ - np.array(L.P[-5]); T_ /= np.linalg.norm(T_); up_ = np.array([0, 0, 1.0]); out_ = np.cross(T_, up_); out_ = out_ * (-1 if out_[1] > 0 else 1); out_ /= np.linalg.norm(out_)   # a gloved fist holding the other arm
        gl = M.plain('g_glove%d' % s, (.016, .016, .019), .38, coat=.25); pl_ = e_ + T_ * .055; fist = S.ellip(tuple(pl_), (.075, .060, .080))
        for q_ in range(4):
            zf_ = .054 - .036 * q_; b0 = pl_ + T_ * .030 + out_ * .030 + up_ * zf_; b1 = pl_ + T_ * .105 + out_ * .012 + up_ * (zf_ - .006); b2 = pl_ + T_ * .135 - out_ * .050 + up_ * (zf_ - .012); fist = S.union(fist, S.tube([tuple(b0), tuple(b1), tuple(b2)], [.024, .024, .021]), k=.008)
            st_ = bl.lathe('g_kn', [(.013, 0), (.010, .008), (.001, .014)], m['zip'], seg=16); st_.rotation_euler = Matrix(S.frame(out_).tolist()).to_euler(); st_.location = [float(v) for v in pl_ + T_ * .040 + out_ * .052 + up_ * zf_]; st_.parent = root
        q = bl.sculpt('g_fist', fist, pl_ - .24, pl_ + .24, .0065, gl); q.parent = root
    # the collar, up round the cube
    cf = S.ellip((0, .05, -.45), (.44, .30, .40))
    dd = G.conform(cf, [(-.01, -.4), (.01, -.4), (.01, -.38), (-.01, -.38)], start=-1.0, h=.02)[3]
    for s in (-1, 1):
        poly = [(s * .035, -.48), (s * .175, -.335), (s * .395, -.180), (s * .425, -.300), (s * .330, -.470), (s * .120, -.640), (s * .050, -.700)]
        V, Q, xz, _ = G.conform(cf, poly, start=-1.0, offset=.012, thick=.028, h=.010, swell=.012)
        q = bl.make_mesh('g_lapel', V, Q, m['collar'], uv=xz); q.parent = root
        bx = S.catmull([(s * .365, -.10, -.36), (s * .395, .06, -.335), (s * .300, .235, -.335), (s * .130, .295, -.345), (0, .305, -.350)], 8)
        wall = []
        for q_, p_ in enumerate(bx):
            f_ = q_ / (len(bx) - 1); out_ = np.array([p_[0], p_[1] - .02, 0]); out_ /= np.linalg.norm(out_); hgt = .30 - .13 * f_
            wall.append(S.cone(tuple(p_ - out_ * .05 + np.array([0, 0, -.12])), tuple(p_ + out_ * .045 + np.array([0, 0, hgt - .12])), .040, .026))
        q = bl.sculpt('g_collar', S.union(*wall, k=.035), (-.7, -.3, -.6), (.7, .5, .1), .010, m['collar'], disp=lambda P, N: S.fbm(P * 6, 2, 4) * .010); q.parent = root
        for k in range(5):                                              # studs
            f = .2 + .15 * k; p = np.array(poly[2]) * f + np.array(poly[0]) * (1 - f)
            pp, nn = dd([(p[0] + s * .020, p[1] - .035)])
            c = bl.lathe('stud', [(.016, 0), (.012, .009), (.001, .017)], m['zip'], seg=20); c.rotation_euler = Matrix(S.frame(nn[0]).tolist()).to_euler(); c.location = [float(x) for x in pp[0] + nn[0] * .040]; c.parent = root
        for k in range(6):
            t = k / 5 * 1.6 - .8; pp = (s * (.350 + .07 * np.cos(t)), .02 - .125 * np.sin(t), -.395 + .02 * np.cos(t))
            c = bl.lathe('stud', [(.018, 0), (.014, .010), (.001, .020)], m['zip'], seg=20); c.location = pp; c.rotation_euler = (math.radians(30 * np.sin(t)), math.radians(s * 28), 0); c.parent = root
    for i in range(26):                                                 # the slanted zip
        q = bl.bevel_box('tooth', (.020, .012, .009), m['zip'], .003, 2, loc=(.075 - .0022 * i + (.006 if i % 2 else -.006), -.222 - .008 * np.sin(i / 26 * 3), -.70 - .019 * i)); q.parent = root
    # his verdict on his back
    t = bl.text('g_patch', back, 'fonts/BarlowCondensed-Bold.ttf', .225, M.felt('g_patch', srgb('#d8412f'), scale=3), .012, .003, rot=(90, 0, 180)); t.location = (0, .262, -.700); t.parent = root
    rod((0, 0, -.40), (0, 0, -.24), .10, m['alu'], root)
    head.rotation_euler = (math.radians(tilt[0]), math.radians(tilt[1]), math.radians(turn))
    return root, head


# ------------------------------------------------------------------------------------------------ GEM & MINI
def knit_disp(uv, gauge=.030, amp=.0075):
    """Rows of V stitches."""
    u, v = uv[:, 0] / gauge, uv[:, 1] / (gauge * .72)
    c = u - np.floor(u) - .5; row = v + np.abs(c) * 1.15; r = row - np.floor(row) - .5
    leg = np.clip(1 - (np.abs(np.abs(c) - .25) / .25) ** 2, 0, 1) * np.clip(1 - (np.abs(r) / .52) ** 2.2, 0, 1)
    return amp * (leg ** .7 - .35)


def gemmini(m, eg='wow', em='doubt', amp=.15, turn=(0.0, 0.0), strength=3.6, tilt=((0, 0), (0, 0)), seed=4):
    root = bl.empty('gemmini')
    hg = bl.empty('gem_head', (.115, .0, .345)); hm = bl.empty('mini_head', (-.225, .02, .015)); hg.parent = root; hm.parent = root
    # GEM: a cut stone, eight sides, bevelled crown
    oc = np.array([(.225 * np.cos(a), .225 * np.sin(a)) for a in np.radians(np.arange(22.5, 382, 45))]) * [1.0, 1.06]
    gm = M.metal('gem_metal', (.16, .34, .78), .10, .05); mm = M.metal('mini_metal', (.48, .30, .78), .14, .06)

    def prism(name, rings, mat, parent):
        V, Q = [], []
        for (sc, y) in rings:
            V.append(np.stack([oc[:, 0] * sc, np.full(8, y), oc[:, 1] * sc], 1))
        for i in range(len(rings) - 1):
            a = i * 8 + np.arange(8); b = i * 8 + (np.arange(8) + 1) % 8
            Q.append(np.stack([a, b, b + 8, a + 8], 1))
        c0 = len(rings) * 8; V.append(np.array([[0, rings[-1][1] + .04, 0]])); a = (len(rings) - 1) * 8 + np.arange(8); b = (len(rings) - 1) * 8 + (np.arange(8) + 1) % 8
        Q.append(np.stack([a, b, np.full(8, c0), np.full(8, c0)], 1))
        o = bl.make_mesh(name, np.concatenate(V), np.concatenate(Q), mat, smooth=False); md = o.modifiers.new('b', 'BEVEL'); md.width = .006; md.segments = 2; o.parent = parent
    prism('gem_shell', [(.80, -.088), (.84, -.092), (1.0, -.040), (1.04, -.005), (.98, .035), (.62, .100)], gm, hg)
    g2 = np.vstack([oc[i] + (oc[(i + 1) % 8] - oc[i]) * f for i in range(8) for f in np.linspace(0, 1, 6, endpoint=False)]).reshape(-1, 2) * .80
    screen('gem_face', g2, faces.gem(eg, amp), -.089, hg, strength)
    # MINI: a small round one
    ci = np.array([(.158 * np.cos(a), .158 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 72, endpoint=False)])
    o = bl.lathe('mini_shell', [(.140, .072), (.160, .078), (.180, .060), (.186, .020), (.172, -.030), (.110, -.066), (.001, -.074)][::-1], mm, seg=80); o.rotation_euler = (math.radians(90), 0, 0); o.parent = hm
    screen('mini_face', ci * .93, faces.mini(em, amp), -.071, hm, strength, dome=.008)
    an = bl.tube_mesh('mini_ant', [(0.02, .0, .17), (.035, .0, .24), (.03, 0, .30)], .006, m['chrome'], seg=10); an.parent = hm
    q = bl.sculpt('mini_tip', S.sphere((.03, 0, .31), .022), (-.05, -.1, .2), (.1, .1, .4), .004, M.plain('mini_tip', srgb('#7a55b0'), .2, coat=1)); q.parent = hm
    gooseneck([(.095, .0, -.36), (.175, .01, -.18), (.175, .045, .02), (.115, .060, .24)], .030, m['chrome'], root)
    gooseneck([(-.095, .0, -.36), (-.165, .01, -.29), (-.225, .05, -.22), (-.225, .060, -.10)], .026, m['chrome'], root)
    # one jumper, two necks, knitted
    tor = S.union(S.ellip((0, 0, -.64), (.315, .215, .220)), S.ellip((0, 0, -.98), (.300, .215, .32)), k=.18)
    tor = S.inter(tor, S.halfspace((0, 0, -1), 1.22), k=.03)
    nk = [S.cone((sx * .105, 0, -.56), (sx * .118, .004, -.335), .098, .078) for sx in (-1, 1)]
    f = S.union(tor, *nk, k=.07)
    f = S.sub(f, S.cone((.118, 0, -.36), (.125, 0, -.2), .052, .055), k=.02); f = S.sub(f, S.cone((-.118, 0, -.36), (-.13, 0, -.2), .052, .055), k=.02)
    stripes = [srgb('#3d62b8'), srgb('#d9d2ea'), srgb('#7a55b0'), srgb('#d9d2ea')]

    def uvk(P):
        neck = P[:, 2] > -.47; sx = np.sign(P[:, 0]); cx = np.where(neck, sx * .11, 0)
        a = np.arctan2(P[:, 0] - cx, -P[:, 1]); return np.stack([a * np.where(neck, .085, .30), P[:, 2]], 1)

    def col(P, N):
        w = np.floor((P[:, 2] + 2.0 + .004 * np.sin(np.arctan2(P[:, 0], -P[:, 1]) * 8)) / .085).astype(int) % 4
        c = np.array(stripes)[w]; nk_ = P[:, 2] > -.47
        c[nk_ & (P[:, 0] > 0)] = srgb('#3d62b8'); c[nk_ & (P[:, 0] < 0)] = srgb('#7a55b0')
        return c * (1 + .12 * S.fbm(P * 14, 2, 3)[:, None])

    def kd(P, N):
        uv = uvk(P); k = knit_disp(uv); rib = P[:, 2] > -.47
        a = np.arctan2(P[:, 0] - np.sign(P[:, 0]) * .11, -P[:, 1]); k = np.where(rib, .008 * np.sin(a * 18), k)
        return k + S.fbm(P * 4, 2, 3) * .010
    ob, V, Q, N, c = bl.sculpt('jumper', f, (-.5, -.4, -1.35), (.5, .4, -.25), .0072, M.felt('jumper', use_col=True, scale=2.0, sheen=.4), disp=kd, paint=col, keep=True); ob.parent = root
    for s in (-1, 1):                                                   # sleeves hanging, hands tucked under
        L = G.Limb([(s * .235, .01, -.56), (s * .365, -.02, -.75), (s * .350, -.10, -.95), (s * .215, -.20, -1.02)], [.095, .092, .085, .075], smooth=8, k=.02)

        def sd(P, N, L=L):
            return knit_disp(L.uv(P)) + S.fbm(P * 5, 2, 8) * .010
        ob2, V2, Q2, N2, c2 = bl.sculpt('jsleeve', L.f, (-.6, -.45, -1.25), (.6, .3, -.35), .0072, M.felt('jumper2', use_col=True, scale=2.0, sheen=.4), disp=sd, paint=col, keep=True); ob2.parent = root
        fz = bl.fuzz('jfz', V2, Q2, 7000, .020, .00062, M.fibre('jf', .95, .7), c2, seed=5, lift=.45, curl=1.3, k=7); fz.parent = root
    fz = bl.fuzz('jfz', V, Q, 19000, .020, .00062, M.fibre('jf', .95, .7), c, seed=6, lift=.45, curl=1.3, k=7); fz.parent = root
    hg.rotation_euler = (math.radians(tilt[0][0]), math.radians(tilt[0][1]), math.radians(turn[0])); hm.rotation_euler = (math.radians(tilt[1][0]), math.radians(tilt[1][1]), math.radians(turn[1]))
    return root, (hg, hm)
