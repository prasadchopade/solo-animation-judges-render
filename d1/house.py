# Direction 1, the other half of the room: the house. An audience of dressmaker's pins, the judges' row at its true size,
# the ruler they sit at, the shoebox the stage is built in, light in dusty air, and the props the verdicts land on.
import numpy as np, bpy, math
from mathutils import Matrix, Vector
from jl import bl, sdf as S, mats as M, garment as G, wool as W
from jl.sdf import srgb
from d1 import theatre as T, judges as J

FLOOR = -1.47                       # the house floor; the stage floor is z = 0
ROW_Y, HEAD_Z, GAP = -5.6, 1.15, .98
ORDER = ('clause', 'chatty', 'you', 'gemmini', 'grock')
PIN_COLS = ['#efe6d2', '#d8a32c', '#d9553f', '#2f8f8a', '#3556b8', '#7d1f2c', '#8fd0b4', '#b79ad6', '#e9c46a', '#f0f0ea', '#e07a5f', '#1f5f7a']


def xs(i): return (i - 2) * GAP


# ------------------------------------------------------------------------------------------------ the audience
def audience(r0=9.0, rows=7, dr=1.02, spread=36, step=.40, rise=.30, seed=4, z0=FLOOR, centre=(0, 0), skip=None, mole=True, felt_col='#0d2f36', felt=True):
    """Arcs of pins, each row a little higher. Glass heads, steel shafts, some leaning to see better."""
    rng = np.random.default_rng(seed)
    hm = []
    for i, c in enumerate(PIN_COLS):
        m = M.plain('pinh%d' % i, srgb(c), .10, coat=1.0, sss=.05); hm.append(m)
    steel = M.metal('pin_steel', (.75, .75, .74), .18, .06)
    base = bl.sculpt('pin_head', S.sphere((0, 0, 0), 1.0), (-1.1,) * 3, (1.1,) * 3, .10, hm[0]); me = base.data; base.hide_render = True; base.location = (0, 0, -50)
    meshes = []
    for m in hm:
        c = me.copy(); c.materials.clear(); c.materials.append(m); meshes.append(c)
    sh = bl.lathe('pin_shaft', [(.001, 0), (.020, .0), (.020, 1.0), (.001, 1.0)], steel, seg=10); sm = sh.data; sh.hide_render = True; sh.location = (0, 0, -50)
    ft = M.felt('house_felt', srgb(felt_col), scale=.7, sheen=.5); n = 0
    for k in range(rows):
        r = r0 + dr * k; z = z0 + rise * k + .04
        if felt:
            a = np.radians(np.linspace(-spread - 5, spread + 5, 60)); V, q = [], []
            for (rr, zz) in ((r - dr * .5, z0), (r - dr * .5, z), (r - dr * .44, z + .03), (r + dr * .5, z + .03)):
                V.append(np.stack([centre[0] + rr * np.sin(a), centre[1] - rr * np.cos(a), np.full(60, zz)], 1))
            for j in range(3):
                i0 = j * 60 + np.arange(59); q.append(np.stack([i0, i0 + 1, i0 + 61, i0 + 60], 1))
            bl.make_mesh('step', np.concatenate(V), np.concatenate(q), ft)
        m_ = int(2 * math.radians(spread) * r / step)
        for j in range(m_):
            a = math.radians(-spread + 2 * spread * (j + .5 + rng.normal() * .13 + (.5 if k % 2 else 0)) / m_); rr = r + rng.normal() * .07; h = .52 + rng.random() * .30; rad = .100 + rng.random() * .045
            p = np.array([centre[0] + rr * math.sin(a), centre[1] - rr * math.cos(a), z + .02])
            if skip is not None and skip(p): continue
            tilt = rng.normal(size=2) * 5.0
            root = bl.empty('pin', tuple(p), (tilt[0], tilt[1], 0))
            s = bpy.data.objects.new('pin_s', sm); bpy.context.collection.objects.link(s); s.scale = (1, 1, h); s.parent = root
            o = bpy.data.objects.new('pin_h', meshes[int(rng.integers(len(meshes)))]); bpy.context.collection.objects.link(o); o.scale = (rad,) * 3; o.location = (0, 0, h + rad * .7); o.parent = root; n += 1
    bl.log('pins', n)


def mole_guy(loc, yaw=180, scale=1.0):
    """The thief with the mole and the maroon cap, hiding as a pin: a small painted head, a cap, the mole on his cheek."""
    root = bl.empty('mole', loc, (0, 0, yaw), scale)
    skin = M.plain('mole_skin', srgb('#d9a27e'), .25, coat=.6, sss=.1); cap = M.felt('mole_cap', srgb('#6b1420'), scale=3); ink = M.plain('mole_ink', srgb('#2a1510'), .5)
    o = bl.lathe('m_s', [(.001, 0), (.020, 0), (.020, .62), (.001, .62)], M.metal('mole_steel', (.75, .75, .74), .18), seg=12); o.parent = root
    o = bl.sculpt('m_h', S.ellip((0, 0, .72), (.125, .120, .135)), (-.2, -.2, .5), (.2, .2, .95), .012, skin); o.parent = root
    c = S.inter(S.ellip((0, .010, .755), (.138, .136, .120)), S.halfspace((0, 0, -1), -.770), k=.01); c = S.union(c, S.ellip((0, -.125, .775), (.105, .090, .014)), k=.015)
    o = bl.sculpt('m_c', c, (-.25, -.3, .7), (.25, .25, .95), .009, cap); o.parent = root
    for s in (-1, 1):
        o = bl.sculpt('m_e', S.sphere((s * .045, -.112, .735), .014), (s * .045 - .03, -.15, .70), (s * .045 + .03, -.08, .77), .004, ink); o.parent = root
    o = bl.sculpt('m_m', S.sphere((.070, -.100, .690), .013), (.04, -.14, .66), (.10, -.06, .72), .004, ink); o.parent = root
    o = bl.tube_mesh('m_t', [(-.04, -.118, .672), (0, -.126, .668), (.04, -.116, .676)], .006, ink, seg=8); o.parent = root
    return root


def lamp(p, r=.16, power=34):
    o = bl.sculpt('lampdisc', S.sphere((0, 0, 0), r), (-r * 1.3,) * 3, (r * 1.3,) * 3, r / 4, M.emit('lampdisc', bl.kelvin(4300), power)); o.location = p; o.visible_glossy = False; return o


def fairy(n=16, y=-15.5, z=(2.6, 4.6), x=7.5, seed=8, power=9, r=.075, dy=1.6):
    """A string of little warm bulbs at the back of the house (balcony lights)."""
    rng = np.random.default_rng(seed); e = M.emit('fairy', bl.kelvin(2600), power)
    for k in range(len(z)):
        pts = []
        for i in range(n):
            f = i / (n - 1); sag = .55 * (1 - (2 * ((f * 3) % 1) - 1) ** 2); p = (-x + 2 * x * f, y - k * dy + rng.normal() * .1, z[k] - sag + rng.normal() * .03); pts.append(p)
            b = bl.sculpt('fb_', S.sphere((0, 0, 0), r), (-.12,) * 3, (.12,) * 3, .025, e); b.location = p


# ------------------------------------------------------------------------------------------------ the judges' row
PAINT = dict(clause=('CLAUSE', '#5b4a2c', '#2a1d12', '#e9d9b4'), chatty=('CHATTY', '#2c5f57', '#14302c', '#bff0da'), gemmini=('GEM & MINI', '#39396f', '#1c1b40', '#f0eeff'), grock=('GROCK', '#4f1b18', '#140d0b', '#ff6a50'))


def judge(jm, who, e, e2='doubt', amp=.12, st=1.3, yaw=180.0, head=(0, 0, 0), head2=(0, 0, 0), loc=(0, 0, 0), sc=1.0, **kw):
    """One judge, its head centre at loc. yaw turns the body (180 = facing the stage), head = (pitch, roll, turn)."""
    R = math.radians
    if who == 'gemmini':
        r, (a, b) = J.gemmini(jm, e, e2, amp, strength=st, **kw)
        a.rotation_euler = [R(v) for v in head]; b.rotation_euler = [R(v) for v in head2]; b.scale = (1.14,) * 3; b.location = (-.252, -.01, -.002); h = (a, b)
    else:
        r, h = getattr(J, who)(jm, e, amp, strength=st * (.82 if who == 'grock' else 1), **kw); h.rotation_euler = [R(v) for v in head]
        if who == 'grock': h.scale = (1.06,) * 3
    r.location = loc; r.scale = (sc,) * 3; r.rotation_euler = (0, 0, R(yaw)); return r, h


def seat(m, who, x, y=ROW_Y, hz=HEAD_Z, yaw=180.0, cs=1.04, seed=3):
    nm, paint, board, ink = PAINT[who]; z = hz - 1.25 - .29 * cs
    c = T.name_chair(m, nm, paint, board, ink, seed=seed, w=.64, foot=(FLOOR - z) / cs, textw=.86 if who != 'gemmini' else .92); c.scale = (cs,) * 3; c.location = (x, y, z); c.rotation_euler = (0, 0, math.radians(yaw - 180)); return c


def you_chair(m, x=0.0, y=ROW_Y, power=9, sign='both', cs=1.04, z=-.40, tall=1.42, sign_at=1.10, sign_w=.72, yaw=0.0):
    c = T.chair(m, power=power, sign=sign, sign_at=sign_at, sign_w=sign_w, tall=tall, foot=(FLOOR - z) / cs); c.scale = (cs,) * 3; c.location = (x, y, z); c.rotation_euler = (0, 0, math.radians(yaw))
    cu = bl.sculpt('cushion', S.union(S.box((0, 0, .10), (.265, .235, .075), .070), S.ellip((0, 0, .10), (.285, .25, .125)), k=.06), (-.4, -.4, -.05), (.4, .4, .4), .009, M.velvet('cushion', S.srgb('#6a1210'), S.srgb('#d4432c'), 6), disp=lambda P, N: S.fbm(P * 5, 2, 4) * .010 - .034 * np.exp(-((P[:, 0] ** 2 + P[:, 1] ** 2) / .006)) * (P[:, 2] > .12)); cu.parent = c
    pv = M.velvet('cushion_pipe', S.srgb('#4c0b0c'), S.srgb('#a8301f'), 8); q_ = bl.sculpt('cubutton', S.ellip((0, 0, .196), (.034, .034, .016)), (-.06, -.06, .16), (.06, .06, .25), .005, pv); q_.parent = c
    return c


def ruler_tex(w=4096, h=256):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new('RGB', (w, h), (255, 255, 255)); d = ImageDraw.Draw(im); f = ImageFont.truetype('fonts/BarlowCondensed-Bold.ttf', 92); ink = (30, 20, 14)
    for i in range(0, 12 * 16 + 1):
        x = i * w / (12 * 16); L = 120 if i % 16 == 0 else 86 if i % 8 == 0 else 62 if i % 4 == 0 else 38; d.line((x, 0, x, L), fill=ink, width=5 if i % 16 == 0 else 4)
        if i % 16 == 0 and i: d.text((x - 12, 128), str(i // 16), fill=ink, font=f, anchor='ra')
    return (np.asarray(im, np.float32) / 255) ** 2.2


def ruler(y, z, x0=-3.0, x1=3.0, depth=.46, thick=.07, name='ruler'):
    """The judges' desk is a wooden ruler: the ticks run along the edge nearest the stage."""
    img = M.image_np('ruler_t', ruler_tex()); m, t = M.new('ruler'); co = M.coord(t); uv = M.attr(t, 'uv2', 'Vector')
    ti = M.nd(t, 'ShaderNodeTexImage', {0: uv}); ti.image = img; ti.extension = 'REPEAT'
    g = M.noise(t, M.nd(t, 'ShaderNodeVectorMath', {0: co, 1: (1.2, 26, 26)}, operation='MULTIPLY'), 2.0, 5, .65); wd = M.ramp(t, g, [(.25, srgb('#7a4d22')), (.55, srgb('#b27c3f')), (.85, srgb('#cf9a58'))])
    ms = M.ramp(t, M.noise(t, co, 2.0, 3, .6), [(.3, (.72, .70, .68)), (.7, (1.05, 1.03, 1.0))]); base = M.mixc(t, 1.0, wd, ms, 'MULTIPLY'); base = M.mixc(t, 1.0, base, ti.outputs[0], 'MULTIPLY')
    M.out(t, M.principled(t, color=base, rough=.42, spec=.4, coat=.15, coat_rough=.2, normal=M.bump(t, g, .12, .004)))
    L = x1 - x0; n = 40; xs_ = np.linspace(x0, x1, n); prof = [(-depth / 2, -thick / 2), (depth / 2 - .05, -thick / 2), (depth / 2, -thick / 2 + .02), (depth / 2, thick / 2 - .03), (depth / 2 - .05, thick / 2), (-depth / 2, thick / 2)]   # bevel on the stage side
    V, uvs = [], []
    for (py, pz) in prof:
        V.append(np.stack([xs_, np.full(n, py), np.full(n, pz)], 1)); uvs.append(np.stack([(xs_ - x0) / 6.0, np.full(n, np.clip(1 - (depth / 2 - py) / .46, 0, 1) if pz > 0 else .02)], 1))
    q = []; k = len(prof)
    for j in range(k):
        a = j * n + np.arange(n - 1); b = ((j + 1) % k) * n + np.arange(n - 1); q.append(np.stack([a, a + 1, b + 1, b], 1))
    o = bl.make_mesh(name, np.concatenate(V), np.concatenate(q), m, uv=np.concatenate(uvs), smooth=False); o.location = (0, y, z); return o


# ------------------------------------------------------------------------------------------------ air
def dust(cam_loc, n=90, box=((-2.5, -4, .3), (2.5, 1.5, 4.2)), seed=3, r=(.0035, .009), power=.5, axis=None, width=.8):
    """Specks of dust: near an axis (a beam) if one is given. They glow a little, as lit dust does."""
    rng = np.random.default_rng(seed); e = M.emit('dust', (1.0, .88, .68), power); base = bl.sculpt('dust0', S.sphere((0, 0, 0), 1.0), (-1.2,) * 3, (1.2,) * 3, .45, e); base.location = (0, 0, -60); base.hide_render = True
    lo, hi = np.array(box[0]), np.array(box[1])
    for i in range(n):
        if axis is not None:
            a, b = np.array(axis[0], float), np.array(axis[1], float); f = rng.random(); R = S.frame(b - a); p = a + (b - a) * f + R @ np.array([rng.normal() * width * (.3 + .7 * f) * .5, rng.normal() * width * (.3 + .7 * f) * .5, 0])
        else: p = lo + (hi - lo) * rng.random(3)
        o = bpy.data.objects.new('dust', base.data); bpy.context.collection.objects.link(o); o.location = [float(v) for v in p]; o.scale = (float(rng.uniform(*r)),) * 3; o.visible_shadow = False; o.visible_diffuse = False; o.visible_glossy = False


def beam(a, b, r0, r1, strength=.10, color=(1, .86, .62), power=1.6, name='beam'):
    return T.beam(a, b, r0, r1, T.beam_mat(name, color, strength, power))


# ------------------------------------------------------------------------------------------------ the shoebox and the table
def kraft(name='kraft', col='#a97c4d'):
    m, t = M.new(name); co = M.coord(t); n1 = M.noise(t, co, 6, 5, .65); n2 = M.noise(t, M.nd(t, 'ShaderNodeVectorMath', {0: co, 1: (2, 2, 60)}, operation='MULTIPLY'), 3.0, 3, .6)
    n3 = M.noise(t, co, 90, 3, .6); c = M.mixc(t, n1.outputs[0], tuple(v * .86 for v in srgb(col)), tuple(min(1, v * 1.06) for v in srgb(col))); c = M.mixc(t, M.maprange(t, n3.outputs[0], .62, .72, 0, .35).outputs[0], c, srgb('#7d5a36')); _ = n2
    M.out(t, M.principled(t, color=c, rough=.85, spec=.15, normal=M.bump(t, M.noise(t, co, 120, 3, .7), .12, .004))); return m


def shoebox(m, w=8.9, y0=-2.75, y1=3.45, z0=FLOOR, z1=6.35, th=.09):
    k = kraft(); wh = M.plain('box_white', srgb('#d9d3c4'), .7, bump_s=.1)
    for s in (-1, 1):
        bl.bevel_box('box', (th, y1 - y0, z1 - z0), k, .015, 2, loc=(s * w / 2, (y0 + y1) / 2, (z0 + z1) / 2))
    bl.bevel_box('box', (w + th, th, z1 - z0), k, .015, 2, loc=(0, y1, (z0 + z1) / 2))
    bl.bevel_box('boxfloor', (w, y1 - y0, th), k, .015, 2, loc=(0, (y0 + y1) / 2, z0 + .02))
    return k, wh


def lid(loc, yaw=0.0, w=9.2, d=3.4, h=1.1, lean=0.0):
    """The shoebox's lid, left on the table, with the label on its end that says the size."""
    root = bl.empty('lid', loc, (lean, 0, yaw)); k = kraft('kraft_lid', '#b08454'); th = .08
    for (sx, sy, sz, lx, ly, lz) in ((w, d, th, 0, 0, h), (w, th, h, 0, -d / 2, h / 2), (w, th, h, 0, d / 2, h / 2), (th, d, h, -w / 2, 0, h / 2), (th, d, h, w / 2, 0, h / 2)): o = bl.bevel_box('lidp', (sx, sy, sz), k, .02, 2, loc=(lx, ly, lz)); o.parent = root
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new('RGB', (600, 360), (236, 230, 214)); d_ = ImageDraw.Draw(im); f = ImageFont.truetype('fonts/BarlowCondensed-Bold.ttf', 150); g = ImageFont.truetype('fonts/BarlowCondensed-Bold.ttf', 60)
    d_.rectangle((14, 14, 586, 346), outline=(40, 30, 26), width=6); d_.text((40, 26), 'SIZE 9', fill=(40, 30, 26), font=f); d_.text((40, 206), 'BROGUES, TAN', fill=(40, 30, 26), font=g)
    for i in range(34): d_.rectangle((40 + i * 8, 284, 40 + i * 8 + (3 if i % 3 else 5), 330), fill=(40, 30, 26))
    img = M.image_np('lid_label', (np.asarray(im, np.float32) / 255) ** 2.2); lm = M.paper('lid_label', (1, 1, 1), img, trans=0.0); V = np.array([(-.95, -d / 2 - .05, h / 2 - .40), (.95, -d / 2 - .05, h / 2 - .40), (.95, -d / 2 - .05, h / 2 + .40), (-.95, -d / 2 - .05, h / 2 + .40)]); q = bl.make_mesh('lid_l', V, np.array([[0, 1, 2, 3]]), lm, uv=np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float), smooth=False); q.parent = root; q.location = (-2.2, 0, 0); return root


# ------------------------------------------------------------------------------------------------ props
def star_poly(r=1.0, inner=.46, n=5):
    return np.array([(r * (1 if i % 2 == 0 else inner) * math.sin(math.pi * i / n), r * (1 if i % 2 == 0 else inner) * math.cos(math.pi * i / n)) for i in range(2 * n)])


def gold_star(r=.2, name='star'):
    """A teacher's gold star, embossed foil: faces -Y."""
    foil, t = M.new('foil'); co = M.coord(t); n = M.noise(t, co, 14 / r * .2, 4, .65, .4)
    M.out(t, M.principled(t, color=(.95, .66, .16), metal=1.0, rough=M.maprange(t, n.outputs[0], .3, .7, .16, .34), normal=M.bump(t, n, .35, .01)))
    P = star_poly(r); c = np.zeros(2); V = [(0, -.16 * r, 0)]; Q = []
    for i, p in enumerate(P): V.append((p[0], -.02 * r if i % 2 == 0 else -.05 * r, p[1]))
    for i in range(10): Q.append((0, 1 + i, 1 + (i + 1) % 10))
    k = len(V)
    for p in P: V.append((p[0], .03 * r, p[1]))
    for i in range(10): Q.append((1 + i, k + i, k + (i + 1) % 10)); Q.append((1 + i, k + (i + 1) % 10, 1 + (i + 1) % 10))
    o = bl.make_mesh(name, np.array(V), np.array(Q), foil, smooth=False); md = o.modifiers.new('b', 'BEVEL'); md.width = .02 * r; md.segments = 2; _ = c; return o


def wax_seal(lines, r=.5, seed=2, col='#a3131a', size=.15, gold=True):
    """A puddle of sealing wax with raised words pressed into it. Lies flat: faces +Z."""
    root = bl.empty('seal'); rng = np.random.default_rng(seed); ph = rng.random(6) * 6.28

    def puddle(P):
        a = np.arctan2(P[:, 1], P[:, 0]); rr = r * (1 + .055 * np.sin(3 * a + ph[0]) + .045 * np.sin(5 * a + ph[1]) + .03 * np.sin(8 * a + ph[2]))
        d = np.hypot(P[:, 0], P[:, 1]) - rr; q = np.stack([d + .055, np.abs(P[:, 2] - .035) - .012], 1)
        return (np.minimum(q.max(1), 0) + np.sqrt((np.maximum(q, 0) ** 2).sum(1)) - .050).astype(np.float32)
    f = S.sub(puddle, S.inter(S.cone((0, 0, .062), (0, 0, .30), r * .74, r * .75), S.halfspace((0, 0, -1), -.062)), k=.016)
    wax, t = M.new('wax'); co = M.coord(t); n = M.noise(t, co, 7, 4, .6)
    M.out(t, M.principled(t, color=M.mixc(t, n.outputs[0], tuple(v * .7 for v in srgb(col)), srgb(col)), rough=.30, spec=.5, sss=.12, sss_r=(1, .2, .15), sss_s=.03, coat=.35, coat_rough=.15, normal=M.bump(t, M.noise(t, co, 22, 3, .6), .18, .01)))
    o = bl.sculpt('wax', f, (-r * 1.3, -r * 1.3, -.06), (r * 1.3, r * 1.3, .16), r / 60, wax, disp=lambda P, N: S.fbm(P * 8, 3, 5) * .006); o.parent = root
    gilt = M.metal('gilt', (.80, .55, .20), .40, .16, dark=(.38, .22, .07)) if gold else wax
    o = bl.tube_mesh('waxring', [(r * .64 * math.cos(a), r * .64 * math.sin(a), .066) for a in np.linspace(0, 2 * math.pi, 90, endpoint=False)], .013, gilt, seg=10, closed=True); o.parent = root
    for i, l in enumerate(lines):
        tx = bl.text('waxt', l, 'fonts/BarlowCondensed-Bold.ttf', size, gilt, .014, .006, rot=(0, 0, 0)); tx.location = (0, ((len(lines) - 1) / 2 - i) * size * 1.02, .062); tx.parent = root; tx.data.space_character = 1.04
    return root


def stamp(m, h=1.5, r=.40):
    """The wooden-handled brass stamp, standing on its face."""
    root = bl.empty('stamp')
    o = bl.lathe('st_b', [(.001, 0), (r, 0), (r * 1.03, .03), (r * 1.03, .16), (r * .93, .22), (r * .45, .27), (r * .36, .36), (.001, .36)][::-1], m['brass'], seg=80); o.parent = root
    o = bl.lathe('st_h', [(.001, .34), (.12, .34), (.15, .40), (.13, .55), (.17, .80), (.24, 1.05), (.27, 1.22), (.22, 1.40), (.10, 1.48), (.001, 1.49)][::-1], M.wood('st_w', srgb('#3c1c10'), srgb('#7a4426'), 1.6, 'Z', .3, coat=.5), seg=64); o.parent = root
    return root


def page(w=3.2, d=3.6, img=None, n=60, seed=3, curl_=.10, name='page', tint='#e9dfc8', uvs=.62):
    """A sheet of the contract, not quite flat."""
    rng = np.random.default_rng(seed); x = np.linspace(-w / 2, w / 2, n); y = np.linspace(-d / 2, d / 2, n); X, Y = np.meshgrid(x, y, indexing='ij')
    Z = curl_ * (.5 * np.sin(X * .9 + 1) + .35 * np.sin(Y * 1.3 + .4)) * .25 + .10 * np.clip((X / (w / 2)) ** 6 + (Y / (d / 2)) ** 6, 0, 2) * curl_ * 6 * .3
    V = np.stack([X, Y, Z], -1).reshape(-1, 3); i = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)[None]).ravel(); _ = rng
    o = bl.make_mesh(name, V, np.stack([i, i + n, i + n + 1, i + 1], 1), M.paper('page_' + name, srgb(tint), img, trans=.05), uv=np.stack([(X * uvs + .5).ravel(), (Y * uvs + .5).ravel()], 1)); md = o.modifiers.new('s', 'SOLIDIFY'); md.thickness = .006; return o


def fly_board(m, text, w=.95, h=.40, board='#24333a', ink='#f0dfb4', size=.25, up=3.0, seed=1):
    """A painted board let down on two strings."""
    root = bl.empty('fly'); P = T.rr(w, h, .03); o = bl.extrude_poly('flyb', P, .05, T.painted_wood('fly_' + text, srgb(board), wear=.3, scale=2), .008, 3); o.parent = root
    b = [(x * (w - .07) / w, -.029, z * (h - .07) / h) for x, z in P]; ik = M.plain('fly_i' + text, srgb(ink), .5, bump_s=.2, scale=4); o = bl.tube_mesh('flyr', b, .008, ik, seg=6, closed=True); o.parent = root
    T.painted_letters(text, size, ik, root, -.030, 0, seed=seed, maxw=w * .84)
    for s in (-1, 1):
        o = bl.tube_mesh('flys', [(s * w * .38, 0, h / 2 - .02), (s * w * .38, .01, up / 2), (s * w * .37, 0, up)], .010, M.felt('fly_str', srgb('#c9b48a'), scale=4), seg=8); o.parent = root
        q = bl.tube_mesh('flyk', [(s * w * .38 - .02, -.03, h / 2 - .05), (s * w * .38, -.045, h / 2 - .03), (s * w * .38 + .02, -.03, h / 2 - .05)], .014, M.felt('fly_kn', srgb('#c9b48a'), scale=4), seg=8); q.parent = root
    return root


def mirror_house(mir, spine, t0=8.4):
    """The house as the mirror sees it: strings of bulbs and some pins, beyond Frank's back. Out of every camera's own view."""
    m0, sp = np.array(mir, float), np.array(spine, float); d = sp - m0; d[2] = 0; d /= np.linalg.norm(d); pr = np.array([-d[1], d[0], 0.0]); rg = np.random.default_rng(4); em = M.emit('mh_bulb', bl.kelvin(2500), 16)
    def copy(src, nm):
        o = bpy.data.objects.new(nm, src.data); bpy.context.scene.collection.objects.link(o); return o
    b0 = bl.sculpt('mh_b', S.sphere((0, 0, 0), .050), (-.06,) * 3, (.06,) * 3, .016, em); p0 = {}; n_ = 0          # one bulb and one pin per colour, the rest are copies
    for k in range(5):
        for j in range(9): u = (j - 4) * .52 + .13 * (k % 2); q = m0 + d * (t0 + 1.5 * k) + pr * u; o = b0 if n_ == 0 else copy(b0, 'mh_b'); n_ += 1; o.location = (float(q[0]), float(q[1]), 2.55 + .62 * k + .10 * u * u - .06 * (j % 2)); o.visible_diffuse = False
    for k in range(70):
        q = m0 + d * rg.uniform(t0 - .6, t0 + 5) + pr * rg.uniform(-2.4, 2.4); c_ = k % 8
        if c_ not in p0: o = p0[c_] = bl.sculpt('mh_p', S.sphere((0, 0, 0), .105), (-.12,) * 3, (.12,) * 3, .030, M.plain('mhp%d' % c_, srgb(PIN_COLS[c_]), .14, coat=1.0))
        else: o = copy(p0[c_], 'mh_p')
        o.location = (float(q[0]), float(q[1]), float(rg.uniform(-.1, 1.5)))
    q = m0 + d * (t0 + 1.5); bl.light('AREA', (float(q[0]), float(q[1]), 4.6), (float(q[0]), float(q[1]), .5), 150, bl.kelvin(3800), 3.0, name='mh_light')


def coin(sym, r=.3, col=(.80, .55, .24)):
    """A worn coin, its mark raised. Lies flat: faces +Z."""
    root = bl.empty('coin'); mt = M.metal('coin_' + sym, col, .26, .16, dark=tuple(c * .45 for c in col))
    o = bl.lathe('coin_b', [(.001, .0), (r * .97, .0), (r, .012), (r, .050), (r * .975, .062), (r * .88, .062), (r * .85, .046), (.001, .044)][::-1], mt, seg=96); o.parent = root
    for k in range(64):
        a = k / 64 * 2 * math.pi; q = bl.lathe('bead', [(.001, .016), (.012, .010), (.014, 0)][::-1], mt, seg=10, loc=(r * .80 * math.cos(a), r * .80 * math.sin(a), .045)); q.parent = root
    en = M.plain('enamel_' + sym, srgb('#123f9a' if sym == 'tick' else '#4a1f96'), .22, coat=1.0)
    if sym == 'tick': q = bl.tube_mesh('cs', [(-r * .40, .0, .052), (-r * .10, -r * .32, .054), (r * .46, r * .38, .052)], r * .125, en, seg=14, squash=.5); q.parent = root
    else:
        q = bl.text('cs', sym, 'fonts/BarlowCondensed-Bold.ttf', r * 1.42, en, .022, .008, rot=(0, 0, 0)); q.location = (0, 0, .052); q.parent = root
    return root


def scroll(m, pts, width=.62, roll=.16, name='scroll', img=None):
    """The gown unrolled: a long strip of contract along a path, its end still rolled up."""
    P = S.catmull(pts, 16); n = len(P); Tn = np.gradient(P, axis=0); Tn /= np.linalg.norm(Tn, axis=1, keepdims=True); side = np.tile(np.array([1.0, 0, 0]), (n, 1)); side -= (side * Tn).sum(1, keepdims=True) * Tn; side /= np.linalg.norm(side, axis=1, keepdims=True)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); V, uv = [], []; nu = 9
    for k in range(nu):
        f = k / (nu - 1) - .5; V.append(P + side * f * width + np.cross(side, Tn) * (.012 * math.cos(f * 6))); uv.append(np.stack([np.full(n, f * .62), L * .62], 1))
    q = []
    for k in range(nu - 1):
        a = k * n + np.arange(n - 1); q.append(np.stack([a, a + 1, a + 1 + n, a + n], 1))
    o = bl.make_mesh(name, np.concatenate(V), np.concatenate(q), m, uv=np.concatenate(uv)); md = o.modifiers.new('s', 'SOLIDIFY'); md.thickness = .006
    c = J.curl(m, width, roll, 3.2, None, tuple(P[-1] + np.array([0, -roll * .5, roll * .9])), None, seed=9, tight=.72); return o, c


def knock_arm(m, root):
    """GROCK's verdict: a gloved fist against the side of its own head."""
    pts = [(.385, .02, -.50), (.60, -.03, -.62), (.74, -.14, -.40), (.60, -.26, -.10), (.425, -.30, .135)]
    L = G.Limb(pts, [.118, .112, .100, .092, .084], smooth=8, k=.02); ef = G.elbow_folds(L, L.L[-1] * .45, np.array([-.8, -.3, .4]), amp=.016, width=.16, n=4, seed=6); sf = G.soft_folds(L, .005, seed=12)
    q = bl.sculpt('g_sleeve_k', L.f, (.15, -.45, -.85), (1.05, .30, .35), .010, m['leather'], disp=lambda P, N: ef(P, N) + sf(P, N)); q.parent = root
    e_ = np.array(L.P[-1]); T_ = e_ - np.array(L.P[-5]); T_ /= np.linalg.norm(T_); out_ = np.array([-.86, -.30, .42]); out_ /= np.linalg.norm(out_); up_ = np.cross(T_, out_); up_ /= np.linalg.norm(up_); gl = M.plain('g_glove_k', (.016, .016, .019), .38, coat=.25); pl_ = e_ + T_ * .060; f = S.ellip(tuple(pl_), (.082, .078, .085))
    for k in range(4):
        z_ = .058 - .038 * k; b0 = pl_ + T_ * .030 + out_ * .034 + up_ * z_; b1 = pl_ + T_ * .100 + out_ * .016 + up_ * z_; b2 = pl_ + T_ * .118 - out_ * .046 + up_ * (z_ - .006); f = S.union(f, S.tube([tuple(b0), tuple(b1), tuple(b2)], [.026, .026, .022]), k=.008)
        st = bl.lathe('g_knk', [(.013, 0), (.010, .008), (.001, .014)], m['zip'], seg=16); st.rotation_euler = Matrix(S.frame(out_).tolist()).to_euler(); st.location = [float(v) for v in pl_ + T_ * .044 + out_ * .058 + up_ * z_]; st.parent = root
    q = bl.sculpt('g_fist_k', f, pl_ - .26, pl_ + .26, .0065, gl); q.parent = root
    ring = [L.P[-2] + (L.R[-2] + .004) * (np.cos(t) * L.U[-2] + np.sin(t) * L.W[-2]) for t in np.linspace(0, 2 * np.pi, 36, endpoint=False)]; q = bl.tube_mesh('g_cuff_k', ring, .016, m['leather'], seg=10, closed=True); q.parent = root
