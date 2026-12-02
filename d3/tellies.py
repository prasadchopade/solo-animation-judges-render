# Direction 3's judges: four old televisions, each a different object. Local: the screen's centre at the origin, facing -Y.
import numpy as np, bpy, math
from mathutils import Matrix, Vector
from jl import bl, sdf as S, mats as M, garment as G, faces
from jl.sdf import srgb, v3
from d1.judges import rrect, panel, rod, gooseneck
from .woodman import wood3d


def mats():
    m = {}
    m['walnut'] = wood3d('tv_walnut', srgb('#3a1d0d'), srgb('#8f5a30'), (.1, .2, 1), 11, rough=.28, coat=.7)
    m['teak'] = wood3d('tv_teak', srgb('#6b3a17'), srgb('#b97a42'), (1, .1, .1), 12, rough=.34, coat=.45)
    m['mask'] = M.plain('tv_mask', (.012, .012, .013), .30, coat=.3)
    m['cream'] = M.plain('tv_cream', srgb('#f0e6cd'), .22, coat=.8)
    m['mint'] = M.plain('tv_mint', srgb('#7fd9c2'), .16, coat=1.0, sss=.1)
    m['blue'] = M.plain('tv_blue', srgb('#2f6fd0'), .14, coat=1.0, sss=.1)
    m['lilac'] = M.plain('tv_lilac', srgb('#a783e0'), .16, coat=1.0, sss=.1)
    m['brass'] = M.metal('tv_brass', (.84, .62, .28), .16, .08)
    m['chrome'] = M.metal('tv_chrome', (.86, .87, .88), .07, .05)
    m['tolex'] = M.leather('tv_tolex', (.012, .012, .013), .48, 5.0, worn=(.05, .05, .05))
    m['leather'] = M.leather('tv_leather', (.012, .010, .010), .30, 2.6)
    m['grille'] = grille('tv_grille', srgb('#8c7a52'), srgb('#3b3022'))
    m['grille_s'] = grille('tv_grille_s', srgb('#b9bcc0'), srgb('#3a3c40'))
    m['orange'] = M.plain('tv_orange', srgb('#f06a1f'), .95, sheen=.5, bump_s=.9, scale=3)
    m['tape'] = M.plain('tv_tape', srgb('#b8b5ac'), .55, bump_s=.4, scale=4)
    m['black'] = M.glossblack('tv_black')
    m['zip'] = M.metal('tv_zip', (.72, .70, .66), .25)
    m['paper'] = listing('tv_listing')
    return m


def grille(name, a, b):
    """Woven speaker cloth with a thread of gold."""
    m, t = M.new(name); co = M.coord(t); sp = M.nd(t, 'ShaderNodeSeparateXYZ', {0: co})
    u = M.mth(t, 'SINE', M.mth(t, 'MULTIPLY', sp.outputs[0], 420)); v = M.mth(t, 'SINE', M.mth(t, 'MULTIPLY', sp.outputs[2], 420))
    w = M.mth(t, 'MULTIPLY', u, v); base = M.mixc(t, M.maprange(t, w, -.6, .6).outputs[0], b, a)
    M.out(t, M.principled(t, color=base, rough=.7, spec=.3, normal=M.bump(t, w, .6, .004))); return m


def listing(name):
    """Fan-fold computer paper: pale green bars, sprocket holes, tiny type."""
    from PIL import Image, ImageDraw, ImageFont
    W_, H_ = 1024, 1024; im = Image.new('RGB', (W_, H_), (250, 249, 240)); d = ImageDraw.Draw(im); f = ImageFont.truetype('fonts/Inconsolata.ttf', 17); rng = np.random.default_rng(2)
    words = 'PARTY HEREINAFTER CLAUSE NOTWITHSTANDING SUBJECT SCHEDULE WITHOUT LIMITATION SAVE EXCEPT PROVIDED FOOTNOTE MAY MAY NOT SCORE'.split()
    for i in range(16):
        if i % 2 == 0: d.rectangle((0, i * 64, W_, i * 64 + 63), fill=(206, 232, 208))
        for k in range(3):
            x = 70; y = i * 64 + 4 + k * 20
            while x < W_ - 150:
                w = words[rng.integers(len(words))]; d.text((x, y), w, fill=(70, 74, 92), font=f); x += int(d.textlength(w + ' ', font=f))
                if rng.random() < .08: break
    for i in range(32):
        for x in (20, W_ - 20): d.ellipse((x - 7, i * 32 + 9, x + 7, i * 32 + 23), fill=(120, 116, 105))
    img = M.image_np('listing', (np.asarray(im, np.float32) / 255) ** 2.2); return M.paper(name, srgb('#fffdf6'), img, trans=.10)


def crt(name, outline, img, parent, y=0.0, dome=.035, strength=3.2):
    """A picture tube: bulging glass, the picture glowing in it."""
    P = np.asarray(outline, float); lo, hi = P.min(0), P.max(0); c = (lo + hi) / 2; n = len(P); rings = 18; V, uv = [], []
    for i in range(rings + 1):
        f = i / rings; q = c + (P - c) * f; V.append(np.stack([q[:, 0], np.full(n, y) - dome * (1 - f ** 2.2), q[:, 1]], 1)); uv.append((q - lo) / (hi - lo))
    Q = []
    for i in range(rings):
        a = i * n + np.arange(n); b = i * n + (np.arange(n) + 1) % n; Q.append(np.stack([a, a + n, b + n, b], 1))
    o = bl.make_mesh(name, np.concatenate(V), np.concatenate(Q), M.screen('m_' + name, M.image_np(name, img), strength, tintback=(.010, .013, .012), rough=.05), uv=np.concatenate(uv)); o.parent = parent; return o


def ring_panel(name, outer, inner, depth, mat, parent, y=0.0, bevel=.012):
    o = bl.extrude_poly(name, outer, depth, mat, bevel, 5, holes=(np.asarray(inner)[::-1],)); o.location = (0, y, 0); o.parent = parent; return o


def knob(p, r, mats_, parent, rot=0.0, pointer=True):
    o = bl.lathe('knob', [(.001, r * .55), (r * .62, r * .52), (r * .80, r * .40), (r * .86, r * .10), (r, .0), (r, -r * .1)][::-1], mats_['brass'], seg=48); o.rotation_euler = (math.radians(90), 0, 0); o.location = p; o.parent = parent
    if pointer:
        q = bl.bevel_box('ptr', (r * .14, r * .12, r * .9), mats_['cream'], .004, 2, loc=(p[0], p[1] - r * .56, p[2])); q.rotation_euler = (0, math.radians(rot), 0); q.parent = parent


# ------------------------------------------------------------------------------------------------ CLAUSE: a cathedral set that prints
def clause(m, e='polite', amp=.15, strength=3.0, seed=1, foot=0.0):
    root = bl.empty('clause3'); w, d = .62, .36
    arch = np.array([(w / 2, -.50), (w / 2, .16)] + [(w / 2 * np.cos(a), .16 + .36 * np.sin(a)) for a in np.linspace(0, np.pi, 40)] + [(-w / 2, .16), (-w / 2, -.50)])
    inner = np.array([(.23 * c, .055 + .305 * s_) for c, s_ in [(np.sign(np.cos(a)) * abs(np.cos(a)) ** .5, np.sign(np.sin(a)) * abs(np.sin(a)) ** .5) for a in np.linspace(0, 2 * np.pi, 72, endpoint=False)]])
    ring_panel('c3_front', arch, inner, .08, m['walnut'], root, 0, .018)
    bx = arch * [.985, .985]; panel('c3_box', bx, d, m['walnut'], .02, root, d / 2 + .02)
    for k, (mt, sc, yy, wd) in enumerate((('brass', 1.045, -.030, .0), ('mask', 1.03, -.012, .0))):
        ring_panel('c3_trim', inner * sc, inner * (sc - .050), .035, m[mt], root, yy, .010)
    crt('clause_tv', inner * .985, faces.clause(e, amp, 'crt'), root, .010, .045, strength)
    # an arch of brass inlay, the footnote strip, a comb of slats, two knobs
    ar = [(.268 * np.cos(a), -.048, .16 + .318 * np.sin(a)) for a in np.linspace(0, np.pi, 50)]; q = bl.tube_mesh('c3_in', [(.268, -.048, -.44)] + ar + [(-.268, -.048, -.44)], .006, m['brass'], seg=8); q.parent = root
    tk = bl.empty('tk', (0, -.050, -.305)); tk.parent = root; panel('c3_tick', rrect(.47, .070, .02), .03, m['black'], .008, tk); crt('clause_tick3', rrect(.44, .050, .012), faces.ticker(off=foot), tk, -.016, .004, 2.2)
    for i in range(13):
        q = bl.bevel_box('slat', (.016, .022, .085), m['teak'], .004, 2, loc=(-.18 + .030 * i, -.044, -.410)); q.parent = root
    panel('c3_gr', rrect(.40, .10, .01), .01, m['grille'], .002, root, -.036).location = (0, -.036, -.410)
    for s in (-1, 1): knob((s * .245, -.045, -.410), .030, m, root, s * 40)
    # the wig: fan-fold paper pouring out of a slot on top, folding itself down both sides
    rng = np.random.default_rng(seed)
    for s in (-1, 1):
        pts = [(s * .02, .50 + .02), (s * .16, .535), (s * .30, .46), (s * .385, .36)]; z = .34; k = 0
        while z > -.62:
            pts.append((s * (.345 if k % 2 else .455) + s * rng.normal() * .006 + s * .02 * np.sin(z * 4), z)); z -= .040 + rng.normal() * .002; k += 1
        P = np.array(pts); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); dep = np.linspace(-.5, .5, 9) * .30; V, uv = [], []
        for j, dy in enumerate(dep):
            V.append(np.stack([P[:, 0], np.full(len(P), .12 + dy) + .008 * np.sin(np.arange(len(P)) * 1.7), P[:, 1]], 1)); uv.append(np.stack([np.full(len(P), j / 8), L * 1.25 + (.3 if s > 0 else 0)], 1))
        q = []
        for j in range(8):
            a = j * len(P) + np.arange(len(P) - 1); q.append(np.stack([a, a + 1, a + 1 + len(P), a + len(P)], 1))
        o = bl.make_mesh('fanfold', np.concatenate(V), np.concatenate(q), m['paper'], uv=np.concatenate(uv), smooth=False); md = o.modifiers.new('s', 'SOLIDIFY'); md.thickness = .006; o.parent = root
    q = bl.bevel_box('slot', (.22, .30, .05), m['brass'], .012, 3, loc=(0, .14, .520)); q.parent = root
    return root


# ------------------------------------------------------------------------------------------------ CHATTY: a moulded plastic bubble
def chatty(m, e='hype', amp=.15, strength=3.0, tail=1):
    root = bl.empty('chatty3'); w, h = .64, .50
    out = np.array([(w / 2 * np.sign(np.cos(a)) * abs(np.cos(a)) ** .62, h / 2 * np.sign(np.sin(a)) * abs(np.sin(a)) ** .62) for a in np.linspace(0, 2 * np.pi, 120, endpoint=False)])
    pf = lambda P: G.polydist(P[:, [0, 2]].astype(float), out).astype(np.float32)
    f = S.inter(S.ellip((0, .10, 0), (w * .62, .30, h * .66)), lambda P: pf(P), k=.10); f = S.inter(f, S.box((0, .10, 0), (.5, .20, .5), .02), k=.08)
    tl = S.tube([(tail * .12, .06, -.18), (tail * .19, .05, -.29), (tail * .275, .03, -.375), (tail * .330, .02, -.395)], [.100, .074, .040, .016], k=.02); f = S.union(f, tl, k=.07)
    inn = out * .80; f = S.sub(f, S.inter(S.box((0, -.08, 0), (.4, .06, .4), .01), lambda P: G.polydist(P[:, [0, 2]].astype(float), inn).astype(np.float32), k=.01), k=.02)
    q = bl.sculpt('b3_shell', f, (-.5, -.25, -.5), (.5, .45, .4), .0085, m['mint']); q.parent = root
    ring_panel('b3_chrome', inn * 1.035, inn * .955, .05, m['chrome'], root, -.070, .016)
    crt('chatty_tv', inn * .965, faces.chatty(e, amp, 'crt'), root, -.040, .055, strength)
    th = np.radians(np.linspace(6, 174, 40)); b = bl.tube_mesh('b3_band', [(.372 * np.cos(a), .10, .02 + .372 * np.sin(a)) for a in th], .012, m['chrome'], seg=14, squash=2.4); b.parent = root
    for s in (-1, 1):
        for nm, prof, mt in (('b3_cup', [(.001, .085), (.07, .086), (.112, .062), (.118, .032), (.104, .004), (.001, .0)], 'orange'), ('b3_cap', [(.001, .112), (.040, .110), (.060, .098), (.064, .080), (.001, .076)], 'black')):
            c = bl.lathe(nm, prof[::-1], m[mt], seg=56, loc=(s * .318, .10, .0)); c.rotation_euler = (0, math.radians(90 * s), 0); c.parent = root
    bs = -tail; boom = S.catmull([(bs * .395, .08, -.02), (bs * .410, -.04, -.14), (bs * .330, -.150, -.245), (bs * .190, -.190, -.275)], 12); b = bl.tube_mesh('b3_boom', boom, .009, m['chrome'], seg=12); b.parent = root
    q = bl.sculpt('b3_mic', S.ellip((bs * .155, -.190, -.275), (.058, .048, .048)), (-.4, -.3, -.4), (.4, -.1, -.15), .007, m['orange'], disp=lambda P, N: S.vnoise(P * 70, 3) * .004); q.parent = root
    q = bl.lathe('b3_stem', [(.06, -.26), (.045, -.34), (.05, -.46), (.12, -.60), (.20, -.66), (.001, -.66)][::-1], m['cream'], seg=64, loc=(0, .10, 0)); q.parent = root
    for k in range(3): knob((-.10 + .10 * k, -.095, -.228), .016, m, root, 0, False)
    return root


# ------------------------------------------------------------------------------------------------ GROCK: an amplifier of a telly
def grock(m, e='roast', amp=.2, strength=3.4):
    root = bl.empty('grock3'); a = .58
    q = bl.bevel_box('g3_cube', (a, a * .92, a), m['tolex'], .035, 5, loc=(0, a * .46 - .04, 0)); q.parent = root
    for sx in (-1, 1):
        for sz in (-1, 1):
            c = bl.sculpt('g3_corner', S.sub(S.inter(S.box((0, 0, 0), (.06, .06, .06), .035), S.sphere((-sx * .02, .02, -sz * .02), .098), k=.01), S.box((-sx * .012, .012, -sz * .012), (.056, .056, .056), .03), k=.004), (-.08,) * 3, (.08,) * 3, .006, m['chrome']); c.location = (sx * (a / 2 - .050), -.04 + .050 - .004, sz * (a / 2 - .050)); c.parent = root
    out = rrect(.47, .40, .07, 12); P = out + [0, .045]
    ring_panel('g3_bez', P * 1.0 + (P - [0, .045]) * .10, P, .05, m['chrome'], root, -.050, .014)
    crt('grock_tv', P * 1.0, faces.grock(e, amp, 'crt'), root, -.040, .040, strength)
    rng = np.random.default_rng(11); hit = np.array([.130, -.075]); gm = M.plain('g3_crack', (.60, .63, .66), .08, coat=1.0)
    for i in range(9):
        an = i / 9 * 2 * np.pi + rng.normal() * .25; p = hit.copy(); pts = [p.copy()]; L = rng.uniform(.10, .30)
        for k in range(6):
            p = p + np.array([np.cos(an), np.sin(an)]) * L / 6; an += rng.normal() * .35; p = np.clip(p, [-.215, -.135], [.215, .225]); pts.append(p.copy())
        y_ = [-.040 - .040 * (1 - (min(1, np.hypot(x / .235, (z - .045) / .2))) ** 2.2) - .004 for x, z in pts]
        q = bl.tube_mesh('crk', [(x, y, z) for (x, z), y in zip(pts, y_)], np.linspace(.0032, .0010, 7), gm, seg=6); q.parent = root
    panel('g3_gr', rrect(.50, .105, .02), .02, m['grille_s'], .004, root, -.046).location = (0, -.046, -.215)
    for k in range(4): knob((.02 + .066 * k, -.060, -.215), .022, m, root, (-60, 20, 70, 130)[k])
    for (cx, cz, r_, ww, hh) in ((-.165, .215, -24, .17, .045), (-.20, -.17, 18, .12, .042)):              # gaffer tape
        q = bl.bevel_box('g3_tape', (ww, .006, hh), m['tape'], .002, 2, loc=(cx, -.078, cz)); q.rotation_euler = (0, math.radians(r_), 0); q.parent = root
    # a coat hanger for an aerial, pushed in crooked
    hk = S.catmull([(.06, .22, .28), (.065, .22, .36), (.02, .22, .44), (-.20, .215, .50), (-.215, .215, .53), (-.02, .21, .585), (.07, .21, .61), (.28, .21, .56), (.30, .215, .53), (.10, .22, .455), (.065, .22, .42)], 8); q = bl.tube_mesh('hanger', hk, .0085, m['chrome'], seg=10); q.parent = root
    q = bl.tube_mesh('hook', S.catmull([(.065, .21, .605), (.085, .21, .66), (.115, .21, .70), (.085, .21, .735), (.05, .21, .715)], 8), .0085, m['chrome'], seg=10); q.parent = root
    # leather collar, up
    for s in (-1, 1):
        bx = S.catmull([(s * .365, -.06, -.36), (s * .400, .10, -.345), (s * .330, .33, -.34), (s * .140, .45, -.345), (0, .47, -.35)], 8); wall = []
        for q_, p_ in enumerate(bx):
            f_ = q_ / (len(bx) - 1); o_ = np.array([p_[0], p_[1] - .12, 0]); o_ /= np.linalg.norm(o_); hg = .36 - .10 * f_; wall.append(S.cone(tuple(p_ - o_ * .05 + np.array([0, 0, -.20])), tuple(p_ + o_ * .06 + np.array([0, 0, hg - .12])), .050, .028))
        q = bl.sculpt('g3_collar', S.union(*wall, k=.035), (-.75, -.3, -.75), (.75, .75, .1), .010, m['leather'], disp=lambda P, N: S.fbm(P * 6, 2, 4) * .012); q.parent = root
        for k in range(6):
            c = bl.lathe('stud', [(.018, 0), (.014, .010), (.001, .020)], m['zip'], seg=20); c.location = (s * (.425 + .012 * k), .02 + .02 * k, -.30 + .045 * k); c.rotation_euler = (0, math.radians(s * 80), 0); c.parent = root
    body = S.union(S.ellip((0, .10, -.58), (.50, .26, .24)), k=0); q = bl.sculpt('g3_jacket', S.inter(body, S.halfspace((0, 0, 1), -.36), k=.05), (-.7, -.3, -1.0), (.7, .6, -.2), .014, m['leather'], disp=lambda P, N: S.fbm(P * 4, 3, 7) * .016); q.parent = root
    return root


# ------------------------------------------------------------------------------------------------ GEM & MINI: two portables under one blanket
def granny(P, N, size=.150):
    """Crochet granny squares: rings of colour, dark joins."""
    u = np.arctan2(P[:, 0], -P[:, 1]) * .34; v = P[:, 2]; iu, iv = np.floor(u / size), np.floor(v / size); fu, fv = np.abs(u / size - iu - .5) * 2, np.abs(v / size - iv - .5) * 2
    r = np.maximum(fu, fv); pal = np.array([srgb(c) for c in ('#e9a12f', '#d9483b', '#3f7fc4', '#f2e7d0', '#7a4bb0', '#3f8f6a')]); k = ((iu * 7 + iv * 13) % 6).astype(int)
    ringi = np.clip((r * 4).astype(int), 0, 3); col = pal[(k + ringi * 2) % 6]; col = np.where((r > .86)[:, None], np.array(srgb('#1d1620')), col)
    return col * (1 + .15 * S.fbm(P * 30, 2, 3)[:, None]), r, fu, fv


def gemmini(m, eg='wow', em='doubt', amp=.15, strength=3.0):
    root = bl.empty('gemmini3'); hg = bl.empty('gem3', (.145, .0, .16)); hm = bl.empty('mini3', (-.245, .02, -.075)); hg.parent = root; hm.parent = root
    oc = np.array([(.235 * np.cos(a), .245 * np.sin(a)) for a in np.radians(np.arange(22.5, 382, 45))])
    V, Q = [], []; rings = [(.78, -.095), (.83, -.100), (1.0, -.045), (1.05, .02), (1.0, .10), (.80, .26)]
    for sc, y in rings: V.append(np.stack([oc[:, 0] * sc, np.full(8, y), oc[:, 1] * sc], 1))
    for i in range(len(rings) - 1):
        a = i * 8 + np.arange(8); b = i * 8 + (np.arange(8) + 1) % 8; Q.append(np.stack([a, b, b + 8, a + 8], 1))
    c0 = len(rings) * 8; V.append(np.array([[0, .30, 0]])); a = (len(rings) - 1) * 8 + np.arange(8); b = (len(rings) - 1) * 8 + (np.arange(8) + 1) % 8; Q.append(np.stack([a, b, np.full(8, c0), np.full(8, c0)], 1))
    o = bl.make_mesh('gem3_shell', np.concatenate(V), np.concatenate(Q), m['blue'], smooth=False); md = o.modifiers.new('b', 'BEVEL'); md.width = .010; md.segments = 3; o.parent = hg
    g2 = np.vstack([oc[i] + (oc[(i + 1) % 8] - oc[i]) * f for i in range(8) for f in np.linspace(0, 1, 8, endpoint=False)]).reshape(-1, 2) * .78
    q = bl.tube_mesh('gem3_rim', [(x, -.100, z) for x, z in g2], .012, m['chrome'], seg=10, closed=True); q.parent = hg
    crt('gem_tv', g2, faces.gem(eg, amp, 'crt'), hg, -.092, .035, strength)
    q = bl.tube_mesh('gem3_ant', [(.06, .12, .22), (.16, .13, .42), (.26, .14, .64)], np.array([.010, .008, .006]), m['chrome'], seg=10); q.parent = hg; q = bl.sculpt('tip', S.sphere((.26, .14, .65), .018), (.2, .1, .6), (.3, .2, .7), .004, m['chrome']); q.parent = hg
    o = bl.lathe('mini3_shell', [(.135, .085), (.160, .092), (.188, .066), (.196, .010), (.180, -.080), (.130, -.150), (.001, -.175)][::-1], m['lilac'], seg=80); o.rotation_euler = (math.radians(90), 0, 0); o.parent = hm
    ci = np.array([(.140 * np.cos(a), .140 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 72, endpoint=False)]); q = bl.tube_mesh('mini3_rim', [(x, -.088, z) for x, z in ci], .012, m['chrome'], seg=10, closed=True); q.parent = hm
    crt('mini_tv', ci * .97, faces.mini(em, amp, 'crt'), hm, -.080, .030, strength)
    q = bl.tube_mesh('mini3_ant', S.catmull([(-.05, .06, .17), (-.11, .06, .30), (-.10, .06, .38), (-.18, .06, .46)], 6), .007, m['chrome'], seg=10); q.parent = hm
    q = bl.lathe('mini3_foot', [(.05, -.17), (.04, -.24), (.09, -.30), (.001, -.30)][::-1], m['cream'], seg=40, loc=(0, .05, 0)); q.parent = hm
    # the blanket over both their shoulders
    f = S.union(S.ellip((.10, .10, -.36), (.30, .25, .22)), S.ellip((-.20, .10, -.46), (.27, .24, .20)), S.ellip((-.03, .08, -.74), (.48, .30, .34)), k=.16)

    def dsp(P, N):
        c, r, fu, fv = granny(P, N); st = np.abs(np.sin(r * 4 * np.pi)) * .010 + .006 * np.sin(np.arctan2(fu - .5, fv - .5) * 22); return st + .014 * np.sin(P[:, 0] * 13 + 2 * S.vnoise(P * 2, 4)) + S.fbm(P * 4, 2, 3) * .012
    ob, V, Q, N, c = bl.sculpt('blanket', f, (-.7, -.4, -1.15), (.7, .5, .0), .0085, M.felt('blanket', use_col=True, scale=2.0, sheen=.4), disp=dsp, paint=lambda P, N: granny(P, N)[0], keep=True); ob.parent = root
    fz = bl.fuzz('bfz', V, Q, 7000, .026, .0012, M.fibre('bf'), c, seed=6, lift=.6, curl=.9); fz.parent = root
    return root, (hg, hm)
