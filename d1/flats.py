# THE FRIDAY ROBBER, the sets. Cardboard flats painted like a Victorian toy-theatre sheet (ink lines, flat washes, hatching),
# cut out and stood on the stage, with the 3D pieces the puppets touch. All painted here by code; the only word is BANK.
#   bank(pm, tm)        the bank's front: a teller's window cut in it (a sunburst grille in its arch), a mahogany counter
#                       with a brass edge, a dark booth behind, the brass desk bell. Returns (root, info) for the gloves.
#   steps(pm)           three stone steps, two seat-shaped dents worn side by side in the top one (a big one, a small one)
#   front_door(pm, tm)  her small front door in a whitewashed wall: brass knocker, letterbox, knob, a bell push, a stone
#                       doorstep wide enough for two, a coir mat, a geranium in a terracotta pot
#   sign(tm, which)     the easel with one of its six cards (SIGNS)
# Flats stand with their painted face at y (facing -Y, the audience); x across, z up; the stage floor is z = 0.
import numpy as np, bpy, math
from PIL import Image, ImageDraw, ImageFont, ImageChops, ImageFilter
from jl import bl, sdf as S, mats as M
from jl.sdf import srgb
from d1 import theatre as T, props as P

R = math.radians
FONT = 'fonts/BarlowCondensed-Bold.ttf'
INK = '#3a2a1e'


# ------------------------------------------------------------------------------------------------ painting
class Card:
    """A sheet of card to paint, in the flat's own units (x right, z up)."""

    def __init__(self, x0, z0, w, h, ppu=500, paper='#efe3c6', seed=0):
        self.x0, self.z0, self.w, self.h, self.k = x0, z0, w, h, ppu
        self.W, self.H = int(round(w * ppu)), int(round(h * ppu)); self.rng = np.random.default_rng(seed)
        self.im = Image.new('RGB', (self.W, self.H), paper); self.d = ImageDraw.Draw(self.im)

    def p(self, x, z):
        return ((x - self.x0) * self.k, (self.z0 + self.h - z) * self.k)

    def path(self, pts, closed=False, wob=.0025, step=.02):
        """Densified, with a slow hand-drawn wobble across the line."""
        Pn = np.asarray(pts, float)
        if closed: Pn = np.vstack([Pn, Pn[:1]])
        out = []
        for a, b in zip(Pn[:-1], Pn[1:]):
            n = max(int(np.linalg.norm(b - a) / step), 1); out += [a + (b - a) * f for f in np.arange(n) / n]
        out.append(Pn[-1]); Q = np.array(out)
        if wob and len(Q) > 2:
            L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]); kn = np.arange(0, L[-1] + .3, .3)
            off = np.stack([np.interp(L, kn, self.rng.normal(size=len(kn))), np.interp(L, kn, self.rng.normal(size=len(kn)))], 1) * wob
            if closed: off[-1] = off[0]
            Q = Q + off
        return Q

    def fill(self, pts, col, wob=.0015):
        self.d.polygon([self.p(*q) for q in self.path(pts, True, wob)], fill=col)

    def line(self, pts, col=INK, wd=.009, wob=.0022, closed=False):
        self.d.line([self.p(*q) for q in self.path(pts, closed, wob)], fill=col, width=max(1, int(round(wd * self.k))), joint='curve')

    def rect(self, x0, z0, x1, z1, fill=None, ink=None, wd=.009):
        pts = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
        if fill: self.fill(pts, fill)
        if ink: self.line(pts, ink, wd, closed=True)

    def hatch(self, pts, col=INK, gap=.030, ang=50, wd=.0055):
        """Parallel strokes inside a shape: the engraver's shading."""
        mk = Image.new('L', (self.W, self.H), 0); ImageDraw.Draw(mk).polygon([self.p(*q) for q in pts], fill=255)
        ly = Image.new('L', (self.W, self.H), 0); dl = ImageDraw.Draw(ly); Pn = np.asarray(pts, float); c = Pn.mean(0); rr = np.linalg.norm(Pn - c, axis=1).max() + .05
        u = np.array([math.cos(R(ang)), math.sin(R(ang))]); v = np.array([-u[1], u[0]])
        for s in np.arange(-rr, rr, gap):
            a, b = c + v * s - u * rr, c + v * s + u * rr; dl.line([self.p(*a), self.p(*b)], fill=255, width=max(1, int(round(wd * self.k))))
        self.im.paste(Image.new('RGB', (self.W, self.H), col), (0, 0), ImageChops.multiply(mk, ly))

    def arc(self, cx, cz, r, a0, a1, n=48):
        return [(cx + r * math.cos(a), cz + r * math.sin(a)) for a in np.radians(np.linspace(a0, a1, n))]

    def text(self, s, x, z, cap, col, spacing=1.06, tilt=2.0):
        """Letters painted one by one, centred on (x, z); cap = the capitals' height in units."""
        size = int(cap / .70 * self.k); f = ImageFont.truetype(FONT, size); adv = [f.getlength(ch) * spacing for ch in s]; px0, pz = self.p(x, z); px = px0 - sum(adv) / 2
        for ch, a in zip(s, adv):
            if ch != ' ':
                g = Image.new('L', (int(size * 1.4), int(size * 1.4)), 0); ImageDraw.Draw(g).text((size * .7, size * .7), ch, fill=255, font=f, anchor='mm')
                g = g.rotate(self.rng.normal() * tilt, resample=Image.BICUBIC); jy = self.rng.normal() * cap * .02 * self.k
                self.im.paste(Image.new('RGB', g.size, col), (int(px + a / 2 - size * .7), int(pz + jy - size * .7)), g)
            px += a

    def finish(self, mottle=.045, grain=.03, seed=1):
        """The wash's blotches and the card's grain; returns the linear picture."""
        rng = np.random.default_rng(seed); a = np.asarray(self.im.filter(ImageFilter.GaussianBlur(.6)), np.float32) / 255
        lo = Image.fromarray((rng.random((self.H // 60 + 2, self.W // 60 + 2)) * 255).astype(np.uint8)).resize((self.W, self.H), Image.BICUBIC)
        mid = Image.fromarray((rng.random((self.H // 12 + 2, self.W // 12 + 2)) * 255).astype(np.uint8)).resize((self.W, self.H), Image.BICUBIC)
        hi = Image.fromarray((rng.random((self.H, self.W)) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(.8))
        n = (np.asarray(lo, np.float32) / 255 - .5) * 2 * mottle + (np.asarray(mid, np.float32) / 255 - .5) * mottle * .6 + (np.asarray(hi, np.float32) / 255 - .5) * 2 * grain
        return np.clip(a * (1 + n[..., None]), 0, 1) ** 2.2


def card_mat(name, img, x0, z0, w, h, kraft='#a57a4c', rough=.68):
    """Painted card: the picture on its face, corrugated board on its cut edges, kraft behind."""
    m, t = M.new(name); co = M.coord(t); sp = M.nd(t, 'ShaderNodeSeparateXYZ', {0: co})
    uv = M.nd(t, 'ShaderNodeCombineXYZ', {0: M.maprange(t, sp.outputs[0], x0, x0 + w), 1: M.maprange(t, sp.outputs[1], z0, z0 + h)})
    ti = M.nd(t, 'ShaderNodeTexImage', {0: uv}); ti.image = img; ti.extension = 'EXTEND'; ti.interpolation = 'Cubic'
    on = M.nd(t, 'ShaderNodeVectorTransform', {0: M.nd(t, 'ShaderNodeNewGeometry').outputs['Normal']}, vector_type='NORMAL', convert_from='WORLD', convert_to='OBJECT')
    front = M.maprange(t, M.nd(t, 'ShaderNodeSeparateXYZ', {0: on}).outputs[2], .55, .75)
    fl = M.mth(t, 'SINE', M.mth(t, 'MULTIPLY', M.mth(t, 'ADD', sp.outputs[0], sp.outputs[1]), 240.0)); kc = srgb(kraft)
    col = M.mixc(t, front, M.mixc(t, M.maprange(t, fl, -1, 1).outputs[0], tuple(c * .6 for c in kc), kc), ti.outputs[0])
    n1 = M.noise(t, co, 55, 4, .7); n2 = M.noise(t, co, 6, 3, .6); b = M.bump(t, n1, .10, .003); b = M.bump(t, n2, .08, .02, b)
    M.out(t, M.principled(t, color=col, rough=M.maprange(t, n2.outputs[0], .3, .7, rough - .06, rough + .08), spec=.3, sheen=.15, normal=b)); return m


def flat(name, outline, card, holes=(), y=0.0, depth=.045):
    """A flat: the outline (x, z) cut from card depth thick, its painted face at y."""
    img = M.image_np(name + '_paint', card.finish())
    o = bl.extrude_poly(name, np.asarray(outline, float), depth, card_mat(name + '_m', img, card.x0, card.z0, card.w, card.h), .004, 2, holes=tuple(np.asarray(q, float) for q in holes))
    o.location = (0, y + depth / 2, 0); return o


def wallpaper(name, a='#1f3b36', b='#2a4d46', stripe='#b89a52'):
    m, t = M.new(name); co = M.coord(t); sp = M.nd(t, 'ShaderNodeSeparateXYZ', {0: co})
    s = M.maprange(t, M.mth(t, 'SINE', M.mth(t, 'MULTIPLY', sp.outputs[0], 48.0)), .88, 1.0); n = M.noise(t, co, 5, 3, .6)
    col = M.mixc(t, M.mth(t, 'MULTIPLY', s, .45), M.mixc(t, n.outputs[0], srgb(a), srgb(b)), srgb(stripe))
    M.out(t, M.principled(t, color=col, rough=.8, spec=.2, normal=M.bump(t, M.noise(t, co, 60, 3, .6), .1, .003))); return m


def stone_mat(name='p_stone', light='#c6c9ca', mid='#a2a6a9', dark='#7b7f84'):
    """Old sandstone: mottled, darker in its cracks and corners; where people sit it's worn smooth, a shade darker, and shines."""
    m, t = M.new(name); co = M.coord(t); dent = M.attr(t, 'dent', 'Fac')
    n1 = M.noise(t, co, 3.2, 4, .62); n2 = M.noise(t, co, 9, 4, .65); n3 = M.noise(t, co, 42, 3, .7)
    base = M.ramp(t, n1, [(.30, srgb(dark)), (.52, srgb(mid)), (.76, srgb(light))])
    fl = M.nd(t, 'ShaderNodeTexVoronoi', {'Vector': co, 'Scale': 130.0}, feature='F1'); fc = M.nd(t, 'ShaderNodeSeparateColor', {0: fl.outputs['Color']}).outputs[0]
    base = M.mixc(t, M.mth(t, 'MULTIPLY', M.mth(t, 'LESS_THAN', fl.outputs['Distance'], .22), M.mth(t, 'GREATER_THAN', fc, .72)), base, srgb('#55575c'))   # dark grains in the stone
    st = M.noise(t, M.nd(t, 'ShaderNodeVectorMath', {0: co, 1: (26.0, 26.0, 1.6)}, operation='MULTIPLY'), 2.0, 3, .6)
    base = M.mixc(t, M.mth(t, 'MULTIPLY', M.maprange(t, st.outputs[0], .55, .75), .45), base, srgb('#6d6a63'))                                         # rain streaks
    base = M.mixc(t, 1.0, base, M.ramp(t, n2, [(.3, (.86, .86, .86)), (.7, (1.06, 1.06, 1.06))]), 'MULTIPLY')
    ao = M.nd(t, 'ShaderNodeAmbientOcclusion', {'Distance': .07}); grime = M.maprange(t, ao.outputs['AO'], .50, 1.0, 1.0, 0.0)
    base = M.mixc(t, M.mth(t, 'MULTIPLY', grime, .80), base, srgb('#3b3832'))
    pt = M.maprange(t, M.nd(t, 'ShaderNodeNewGeometry').outputs['Pointiness'], .51, .56)
    base = M.mixc(t, M.mth(t, 'MULTIPLY', pt, .55), base, srgb('#dcdedc'))                                                                              # edges rubbed pale
    up = M.maprange(t, M.nd(t, 'ShaderNodeSeparateXYZ', {0: M.nd(t, 'ShaderNodeNewGeometry').outputs['Normal']}).outputs[2], .3, .9)
    base = M.mixc(t, M.mth(t, 'MULTIPLY', up, .45), base, srgb('#d4d2ca'))                    # treads paler than risers
    base = M.mixc(t, M.mth(t, 'MULTIPLY', dent, .90), base, srgb('#5f574c'))
    rough = M.mth(t, 'ADD', M.maprange(t, n3.outputs[0], .3, .7, .78, .92), M.mth(t, 'MULTIPLY', dent, -.58))
    b = M.bump(t, n3, M.mth(t, 'SUBTRACT', .38, M.mth(t, 'MULTIPLY', dent, .30)), .006); b = M.bump(t, n2, .22, .02, b)
    M.out(t, M.principled(t, color=base, rough=rough, spec=.38, normal=b)); return m


# ------------------------------------------------------------------------------------------------ the bank
BANK = dict(w=3.9, h=4.40, sill=1.70, win=.55, spring=2.62, cornice=3.82)


def bank_card(seed=4):
    B = BANK; w, wn, sl, spg = B['w'], B['win'], B['sill'], B['spring']; c = Card(-w / 2, 0, w, B['h'], 500, '#e7d5ab', seed)
    STONE_D, PIL_C, MAH, MAH_L, TEAL, GOLD = '#cdb78a', '#f0e2bd', '#6c311f', '#9a5434', '#2c5a51', '#efd08a'
    c.rect(-w / 2, 0, w / 2, .26, '#8d8a72', INK); c.line([(-w / 2, .225), (w / 2, .225)], INK, .006)
    for k, z in enumerate(np.arange(.26, 1.62, .27)):                         # rusticated stone below the counter
        c.line([(-w / 2, z), (w / 2, z)], INK, .008); off = .26 * (k % 2)
        for x in np.arange(-w / 2 + off, w / 2, .52):
            if abs(x) > .86: c.line([(x, z), (x, min(z + .27, 1.62))], INK, .007)
        c.hatch([(-w / 2, z), (w / 2, z), (w / 2, z + .035), (-w / 2, z + .035)], STONE_D, .016, 0, .004)
    c.rect(-.86, .26, .86, 1.62, MAH, INK, .010)                             # the counter's panelled front
    for x0, x1 in ((-.76, -.06), (.06, .76)):
        c.rect(x0, .38, x1, 1.48, '#7a3a24', '#3a160c', .008); c.rect(x0 + .06, .46, x1 - .06, 1.40, None, MAH_L, .006)
        c.hatch([(x0, 1.48), (x1, 1.48), (x1 - .06, 1.40), (x0 + .06, 1.40)], '#3a160c', .014, 0, .004)
    c.hatch([(-.86, 1.62), (.86, 1.62), (.86, 1.50), (-.86, 1.50)], '#2a0e06', .012, 35, .005)     # the counter's shadow
    for z in np.arange(1.62, 3.30, .28):                                      # fine ashlar above
        c.line([(-w / 2, z), (w / 2, z)], '#9c8557', .005)
    for xc in (-1.66, -1.02, 1.02, 1.66):                                     # four pilasters
        c.rect(xc - .15, .26, xc + .15, 3.30, PIL_C, INK, .010)
        for k in range(1, 5): c.line([(xc - .15 + .06 * k, .48), (xc - .15 + .06 * k, 3.06)], '#a48d60', .006)
        c.rect(xc - .18, .26, xc + .18, .44, '#e2cfa2', INK, .009); c.line([(xc - .18, .36), (xc + .18, .36)], INK, .006)
        c.rect(xc - .20, 3.10, xc + .20, 3.30, '#e2cfa2', INK, .009)
        for s in (-1, 1): c.line(c.arc(xc + s * .12, 3.16, .055, 0, 330), INK, .007)
        c.hatch([(xc + .08, .44), (xc + .15, .44), (xc + .15, 3.10), (xc + .08, 3.10)], STONE_D, .018, 70, .005)
    arch = [(-wn - .13, sl), (wn + .13, sl), (wn + .13, spg)] + c.arc(0, spg, wn + .13, 0, 180, 60)[1:]
    c.fill(arch, MAH); c.line(arch, INK, .011, closed=True)
    c.fill([(-.10, spg + wn + .17), (.10, spg + wn + .17), (.075, spg + wn - .02), (-.075, spg + wn - .02)], PIL_C); c.line([(-.10, spg + wn + .17), (.10, spg + wn + .17), (.075, spg + wn - .02), (-.075, spg + wn - .02)], INK, .008, closed=True)
    c.line(c.arc(0, spg, wn + .06, 0, 180), '#3a160c', .007); c.line([(-wn - .06, sl + .02), (-wn - .06, spg)], '#3a160c', .007); c.line([(wn + .06, sl + .02), (wn + .06, spg)], '#3a160c', .007)
    c.rect(-w / 2, 3.30, w / 2, 3.40, '#e2cfa2', INK, .009)                  # architrave, frieze with BANK, cornice with dentils
    c.rect(-w / 2, 3.40, w / 2, 3.72, TEAL, INK, .011); c.text('BANK', 0, 3.56, .235, GOLD, 1.12)
    c.rect(-w / 2, 3.72, w / 2, B['cornice'], '#e2cfa2', INK, .009)
    for x in np.arange(-w / 2 + .03, w / 2, .075): c.rect(x, 3.73, x + .038, 3.775, '#c4ad7e', None)
    ped = [(-w / 2, B['cornice']), (w / 2, B['cornice']), (0, B['h'])]; c.line(ped, INK, .011, closed=True)
    c.line([(-w / 2 + .30, B['cornice'] + .05), (w / 2 - .30, B['cornice'] + .05), (0, B['h'] - .09)], INK, .007, closed=True)
    c.fill(c.arc(0, 3.99, .10, 0, 360, 40), '#d8c08c'); c.line(c.arc(0, 3.99, .10, 0, 360, 40), INK, .007, closed=True)
    for a in range(0, 360, 45): c.line([(math.cos(R(a)) * .10, 3.99 + math.sin(R(a)) * .10), (math.cos(R(a)) * .17, 3.99 + math.sin(R(a)) * .17)], INK, .007)
    c.hatch([(-w / 2, 3.30), (w / 2, 3.30), (w / 2, 3.25), (-w / 2, 3.25)], STONE_D, .014, 0, .004)
    return c


def bank(pm, tm, y=.30, bell_x=.28, lamp=30.0, seed=4):
    """The bank's front, its face at y. Returns (root, dict(sill=the middle of the window's sill, bell_top=the plunger's top))."""
    B = BANK; w, wn, sl, spg = B['w'], B['win'], B['sill'], B['spring']; root = bl.empty('bank')
    outline = [(-w / 2, 0), (w / 2, 0), (w / 2, 3.70), (w / 2 + .05, 3.70), (w / 2 + .05, B['cornice']), (0, B['h']), (-w / 2 - .05, B['cornice']), (-w / 2 - .05, 3.70), (-w / 2, 3.70)]
    hole = [(-wn, sl), (wn, sl), (wn, spg)] + [(wn * math.cos(a), spg + wn * math.sin(a)) for a in np.radians(np.linspace(0, 180, 48))][1:]
    fl = flat('bank_flat', outline, bank_card(seed), (hole,), y); fl.parent = root
    mah = M.wood('p_mahog', srgb('#2a0f08'), srgb('#6e2e18'), 2.0, 'X', .32, coat=.45, ring=7)
    q = bl.bevel_box('bank_counter', (1.76, .97, .085), mah, .016, 3, loc=(0, y - .24, sl - .0425)); q.parent = root
    q = bl.tube_mesh('bank_brass_edge', [(-.88, y - .725, sl - .022), (0, y - .725, sl - .022), (.88, y - .725, sl - .022)], .017, pm['brass'], seg=14); q.parent = root
    for s in (-1, 1):
        q = bl.bevel_box('bank_bracket', (.075, .62, .30), mah, .02, 3, loc=(s * .64, y - .36, sl - .085 - .15)); q.parent = root
    wp = wallpaper('p_wallpaper')
    for size, loc in (((1.56, .03, 1.85), (0, y + .66, sl + .80)), ((.03, .66, 1.85), (-.78, y + .33, sl + .80)), ((.03, .66, 1.85), (.78, y + .33, sl + .80)), ((1.56, .66, .03), (0, y + .33, sl + 1.72))):
        q = bl.bevel_box('bank_booth', size, wp, .005, 1, loc=loc); q.parent = root
    gy = y + .022; br = pm['brass']
    q = bl.tube_mesh('bank_grille', [(-wn, gy, spg), (0, gy, spg), (wn, gy, spg)], .012, br, seg=10); q.parent = root
    q = bl.tube_mesh('bank_grille', [(.11 * math.cos(a), gy, spg + .11 * math.sin(a)) for a in np.radians(np.linspace(0, 180, 24))], .011, br, seg=10); q.parent = root
    for a in np.radians((16, 40, 64, 90, 116, 140, 164)):
        q = bl.tube_mesh('bank_grille', [(.11 * math.cos(a), gy, spg + .11 * math.sin(a)), ((wn + .01) * math.cos(a), gy, spg + (wn + .01) * math.sin(a))], .0095, br, seg=10); q.parent = root
    bell, top = P.desk_bell(pm); bell.location = (bell_x, y - .27, sl); bell.parent = root
    if lamp: bl.light('AREA', (0, y + .42, sl + 1.55), (0, y - .2, sl + .4), lamp, bl.kelvin(3000), .6, name='booth_lamp')
    return root, dict(sill=(0, y, sl), bell_top=(bell_x, y - .27, sl + top))


# ------------------------------------------------------------------------------------------------ the steps
def bounded(f, lo, hi):
    """f evaluated only inside its box; outside, the distance to the box (for small details on a big shape)."""
    lo, hi = np.asarray(lo, np.float32), np.asarray(hi, np.float32)

    def g(P):
        q = np.maximum(np.maximum(lo - P, P - hi), 0); d = np.sqrt((q * q).sum(1)).astype(np.float32) + np.float32(.02); i = np.where(d <= .02)[0]
        if len(i): d[i] = f(P[i])
        return d
    return g


def steps_sdf(w=2.7, rise=.25, tread=.33, top=.66, y0=-.55, seed=5, dents=((-.44, .80, .50, .125), (.47, .54, .38, .088)), crack_x=-.82):
    """Old sandstone steps: rounded by weather, chipped on their edges, the lower nosings worn down in the middle by feet, a crack
    up the middle step and back across it to the riser behind (where a weed grows), and two seat-shaped dents worn side by side
    in the top step, breaking its front edge so they show from the front. dents: (x, width, depth front to back, how deep).
    Returns (shape, the dents' shape, the crack's shape, bounds, where the weed grows)."""
    rng = np.random.default_rng(seed); z3 = 3 * rise; y1, y2 = y0 + tread, y0 + 2 * tread; y3 = y2; yb = y3 + top
    blocks = [S.box((rng.normal() * .004, (y0 + k * tread + yb) / 2, (k + 1) * rise / 2 - .005), (w / 2 - .008 * k, (yb - y0 - k * tread) / 2, (k + 1) * rise / 2 + .005), .055) for k in range(3)]
    f0 = S.union(*blocks)
    slots = [S.box((xj, (y0 + k * tread + yb) / 2, (k + 1) * rise / 2), (.0055, (yb - y0 - k * tread) / 2 + .02, (k + 1) * rise / 2 + .02)) for k, xs in enumerate(((-.62, .55), (-.15, .98), (-1.0, .02, 1.02))) for xj in xs]
    near = lambda Pp: -(f0(Pp) + .016)
    f1 = S.sub(f0, S.inter(S.union(*slots), near), k=.004)
    f1 = S.sub(f1, S.union(*[S.ellip((0, y0 + k * tread + .015, (k + 1) * rise + .022), (.72, .085, .048)) for k in range(2)]), k=.05)   # feet wore the nosings
    chips = []
    for k in range(3):
        yk, zk = y0 + k * tread, (k + 1) * rise
        for x in rng.uniform(-w / 2 + .12, w / 2 - .12, 5):
            if k == 2 and -.92 < x < .82: continue                                   # the dents have that edge
            chips.append(S.ellip((x, yk + .004, zk - .004), (rng.uniform(.03, .06), rng.uniform(.022, .036), rng.uniform(.022, .036))))
        for sx in (-1, 1):
            chips.append(S.ellip((sx * (w / 2 - .008 * k), yk + .01, zk - rng.uniform(.04, rise - .04)), (rng.uniform(.022, .035), rng.uniform(.03, .05), rng.uniform(.03, .05))))
    f1 = S.sub(f1, bounded(S.union(*chips), (-w / 2 - .1, y0 - .1, -.05), (w / 2 + .1, y2 + .1, z3 + .05)), k=.012)
    cx = crack_x
    cp = np.array([(cx - .02, y1 + .004, rise + .015), (cx + .015, y1 + .004, rise + .07), (cx - .03, y1 + .004, rise + .14), (cx + .01, y1 + .004, rise + .20), (cx - .005, y1 + .022, 2 * rise - .012),
                   (cx + .02, y1 + .07, 2 * rise - .004), (cx - .025, y1 + .15, 2 * rise - .004), (cx + .01, y1 + .23, 2 * rise - .004), (cx - .01, y2 - .006, 2 * rise - .004), (cx - .012, y2 + .004, 2 * rise + .05)])
    C = bounded(S.tube(cp, [.006, .009, .011, .012, .014, .012, .010, .009, .007, .005]), cp.min(0) - .06, cp.max(0) + .06); f1 = S.sub(f1, C, k=.004)   # straight runs, sharp turns
    lobes = []
    for xc, wd, dp, dd in dents:
        Rz = dd * 3.0; fac = math.sqrt(1 - (1 - dd / Rz) ** 2); a, b = wd / 2 / fac, dp / 2 / fac; yc, zc = y3 + dp / 2 - .055, z3 + Rz - dd
        lobes.append(S.union(S.ellip((xc - wd * .17, yc, zc), (a * .72, b, Rz)), S.ellip((xc + wd * .17, yc, zc), (a * .72, b, Rz)), k=wd * .25))
    D = S.union(*lobes); f = S.sub(f1, D, k=.035)
    return f, D, C, ((-w / 2 - .06, y0 - .06, -.02), (w / 2 + .06, yb + .06, z3 + .06)), (cx - .012, y2 - .032, 2 * rise)


def sandstone_mat(name='p_sandstone'):
    """Old honey sandstone: bedded and mottled, grimy in its cracks and corners, lichen on the risers, moss in the joints, the
    edges rubbed pale; where people have sat for years it's polished smooth, a shade darker, and has a soft shine."""
    m, t = M.new(name); co = M.coord(t); dent = M.attr(t, 'dent', 'Fac'); geo = M.nd(t, 'ShaderNodeNewGeometry')
    n1 = M.noise(t, co, 2.4, 4, .62); n2 = M.noise(t, co, 10, 4, .65); n3 = M.noise(t, co, 46, 3, .7)
    base = M.ramp(t, n1, [(.28, srgb('#94704a')), (.52, srgb('#b98f60')), (.78, srgb('#d3b07e'))])
    bed = M.noise(t, M.nd(t, 'ShaderNodeVectorMath', {0: co, 1: (1.5, 1.5, 34.0)}, operation='MULTIPLY'), 1.0, 3, .55)
    base = M.mixc(t, M.mth(t, 'MULTIPLY', M.maprange(t, bed.outputs[0], .45, .70), .40), base, srgb('#a07a4e'))
    base = M.mixc(t, 1.0, base, M.ramp(t, n2, [(.3, (.86, .86, .86)), (.7, (1.07, 1.06, 1.05))]), 'MULTIPLY')
    up = M.maprange(t, M.nd(t, 'ShaderNodeSeparateXYZ', {0: geo.outputs['Normal']}).outputs[2], .3, .9)
    base = M.mixc(t, M.mth(t, 'MULTIPLY', up, .35), base, srgb('#d9bf93'))
    li = M.nd(t, 'ShaderNodeTexVoronoi', {'Vector': co, 'Scale': 7.0}, feature='F1'); lc = M.nd(t, 'ShaderNodeSeparateColor', {0: li.outputs['Color']}).outputs[0]
    lich = M.mth(t, 'MULTIPLY', M.mth(t, 'MULTIPLY', M.maprange(t, li.outputs['Distance'], .30, .18), M.mth(t, 'GREATER_THAN', lc, .80)), M.mth(t, 'SUBTRACT', 1.0, up))
    base = M.mixc(t, M.mth(t, 'MULTIPLY', lich, .55), base, srgb('#b9b49a'))
    ao = M.nd(t, 'ShaderNodeAmbientOcclusion', {'Distance': .08}); grime = M.maprange(t, ao.outputs['AO'], .45, 1.0, 1.0, 0.0)
    base = M.mixc(t, M.mth(t, 'MULTIPLY', grime, .80), base, srgb('#3f2d1d'))
    moss = M.mth(t, 'MULTIPLY', M.maprange(t, ao.outputs['AO'], .55, .30), M.maprange(t, M.noise(t, co, 18, 3, .6).outputs[0], .45, .62))
    base = M.mixc(t, M.mth(t, 'MULTIPLY', moss, .7), base, srgb('#56622a'))
    base = M.mixc(t, M.mth(t, 'MULTIPLY', M.maprange(t, geo.outputs['Pointiness'], .51, .56), .5), base, srgb('#e4cda2'))
    base = M.mixc(t, M.mth(t, 'MULTIPLY', dent, .85), base, srgb('#7f5c3a'))
    rough = M.mth(t, 'ADD', M.maprange(t, n3.outputs[0], .3, .7, .80, .94), M.mth(t, 'MULTIPLY', dent, -.62))
    smooth = M.mth(t, 'MAXIMUM', dent, M.mth(t, 'MULTIPLY', up, .55))
    b = M.bump(t, n3, M.mth(t, 'SUBTRACT', .36, M.mth(t, 'MULTIPLY', smooth, .32)), .006); b = M.bump(t, n2, M.mth(t, 'SUBTRACT', .25, M.mth(t, 'MULTIPLY', smooth, .20)), .02, b)
    M.out(t, M.principled(t, color=base, rough=M.mth(t, 'SUBTRACT', rough, M.mth(t, 'MULTIPLY', up, .10)), spec=.40, coat=M.mth(t, 'MULTIPLY', dent, .35), coat_rough=.25, normal=b)); return m


def weed(loc, seed=9, k=1.0):
    """A dandelion seedling in a crack: a rosette of toothed leaves (none into the riser behind it) and one small flower.
    Returns (leaves V, T), the stem's points, the flower's centre."""
    rng = np.random.default_rng(seed); base = np.array(loc, float); Vs, Ts = [], []; nv = 0
    for i in range(9):
        az = np.radians(rng.uniform(185, 355)) if i < 7 else np.radians(rng.uniform(60, 120)); L = rng.uniform(.05, .085) * k; lift = rng.uniform(.35, .8) if i < 7 else 1.6
        d = np.array([math.cos(az), math.sin(az), 0.0]); t = np.linspace(0, 1, 14)
        spine = base + np.outer(t * L * (.35 if i >= 7 else 1), d) + np.outer(np.sin(t * np.pi * .5) * L * lift * .55 - t ** 2 * L * .12 * (i < 7), (0, 0, 1))
        wd = L * .22 * np.sin(np.pi * t) ** .7 * (1 + .40 * (np.sin(t * 30) > 0) * (t > .15)); sd = np.cross(d, (0, 0, 1.0))
        V = np.vstack([spine + sd * wd[:, None], spine + [0, 0, .002], spine - sd * wd[:, None]]); n = 14; j = np.arange(n - 1)
        T_ = P.tris(np.concatenate([np.stack([j, j + 1, n + j + 1, n + j], 1), np.stack([n + j, n + j + 1, 2 * n + j + 1, 2 * n + j], 1)]))
        Vs.append(V); Ts.append(T_ + nv); nv += len(V)
    top = base + [.012 * k, -.010 * k, .085 * k]; stem = S.catmull([tuple(base), tuple(base + [.004, -.006, .045 * k]), tuple(top)], 6)
    return (np.vstack(Vs), np.vstack(Ts)), (stem, top + [0, 0, .006])


_STEPS = {}                                                                     # sculpted once, kept across scene resets


def steps(pm, h=.0065, seed=5, weeds=True, **kw):
    """Three old sandstone steps (see steps_sdf), their front at y0 (default -.55), z = 0 to .75, the weed in their crack."""
    f, D, C, (lo, hi), wl = steps_sdf(seed=seed, **kw)
    worn = lambda Pp, N=None: np.clip(1 - D(Pp) / .035, 0, 1)

    def disp(Pp, N):
        d1, _ = S.worley(Pp * 14 + 3.3, seed + 4); side = np.clip(1.2 - np.abs(N[:, 2]) * 1.4, .15, 1)          # treads worn smooth by feet, risers left rough
        pits = -np.clip(.17 - d1, 0, .17) / .17 * .0028 * side; bed = .0015 * np.sin(Pp[:, 2] * 95 + S.fbm(Pp * 3, 2, seed + 7) * 4) * (np.abs(N[:, 2]) < .5)
        return (S.fbm(Pp * 6, 3, seed) * .0060 + S.fbm(Pp * 24, 2, seed + 1) * .0018 * side + pits + bed) * (1 - .9 * worn(Pp)) * np.clip(C(Pp) / .02, 0, 1)
    root = bl.empty('steps'); key = (h, seed, tuple(sorted(kw.items())))
    if key in _STEPS: V, Q, at = _STEPS[key]; o = bl.make_mesh('steps_stone', V, Q, sandstone_mat(), attrs={'dent': at})
    else: o, V, Q, N, _ = bl.sculpt('steps_stone', f, lo, hi, h, sandstone_mat(), disp=disp, attrs={'dent': worn}, keep=True); _STEPS[key] = (V, Q, worn(V))
    o.parent = root
    if weeds:
        (lv, lt), (sv, fc) = weed(wl, seed + 4)
        q = bl.make_mesh('steps_weed', lv, lt, M.plain('p_weed', srgb('#4b7a2a'), .5, sss=.15, sheen=.25)); q.parent = root
        q = bl.tube_mesh('steps_stem', sv, .0026, M.plain('p_weedstem', srgb('#5d8a35'), .55), seg=8); q.parent = root
        q = bl.sculpt('steps_flower', S.scale3(S.sphere((0, 0, 0), .017), (1, 1, .6)), (-.025,) * 3, (.025,) * 3, .0015, M.plain('p_dandelion', srgb('#f4c21a'), .65, sheen=.6)); q.location = tuple(float(v) for v in fc); q.parent = root
    return root


# ------------------------------------------------------------------------------------------------ her front door
def door_card(dw, dh, dz, seed=6):
    W, Hh = 3.4, 3.7; c = Card(-W / 2, 0, W, Hh, 460, '#ece3cf', seed); rng = np.random.default_rng(seed)
    for k, z in enumerate(np.arange(0, Hh, .118)):                            # whitewashed brick
        off = .135 * (k % 2)
        for x in np.arange(-W / 2 - off, W / 2, .27):
            tint = ['#ebe2cf', '#efe6d4', '#e6d8c4', '#eadfc8', '#e9d4c2'][int(rng.integers(5))]; c.rect(x + .006, z + .006, x + .264, z + .112, tint)
        c.line([(-W / 2, z), (W / 2, z)], '#b8aa90', .007)
        for x in np.arange(-W / 2 - off, W / 2, .27): c.line([(x, z), (x, z + .118)], '#b8aa90', .006)
    c.hatch([(-W / 2, 0), (W / 2, 0), (W / 2, .22), (-W / 2, .22)], '#a3967e', .03, 60, .004)          # splashes at the foot
    wx0, wx1, wz0, wz1 = -1.48, -.98, 1.30, 2.30                                # a little window: lace, a red flower on the sill
    c.rect(wx0 - .06, wz0 - .06, wx1 + .06, wz1 + .06, '#f3efe6', INK, .009); c.rect(wx0, wz0, wx1, wz1, '#2b3a4a', INK, .008)
    c.line([((wx0 + wx1) / 2, wz0), ((wx0 + wx1) / 2, wz1)], '#f3efe6', .022); c.line([(wx0, (wz0 + wz1) / 2), (wx1, (wz0 + wz1) / 2)], '#f3efe6', .022)
    for s in (0, 1):
        x0 = wx0 if s == 0 else (wx0 + wx1) / 2 + .04; x1 = x0 + .21
        pts = [(x0, wz1), (x1, wz1)] + [(x1 - .03 * math.sin(z * 14) - (z - wz0) * .10 * (1 if s == 0 else -1) * 0, z) for z in np.linspace(wz1, wz0 + .20, 10)] + [(x0, wz0 + .20)]
        c.fill(pts, '#f4f0e8'); c.line(pts, '#c9c2b4', .004, closed=True)
    c.rect(wx0 - .10, wz0 - .12, wx1 + .10, wz0 - .05, '#e3dccd', INK, .008)
    for k in range(5): cx = -1.40 + k * .085; c.fill(c.arc(cx, wz0 + .02 + .02 * (k % 2), .035, 0, 360, 18), '#c9372e')
    fz = dz + dh + .16; c.fill([(-dw / 2 - .04, fz)] + c.arc(0, fz, dw / 2 + .04, 180, 0, 40)[1:], '#f3efe6')     # the fanlight
    c.fill(c.arc(0, fz, dw / 2 - .04, 180, 0, 40), '#26323f'); c.line(c.arc(0, fz, dw / 2 + .04, 180, 0, 40) + [(-dw / 2 - .04, fz)], INK, .009, closed=True)
    for a in (30, 60, 90, 120, 150): c.line([(0, fz), (math.cos(R(a)) * (dw / 2 - .04), fz + math.sin(R(a)) * (dw / 2 - .04))], '#f3efe6', .016)
    c.fill(c.arc(0, fz, .10, 180, 0, 20), '#f3efe6')
    return c


def coir_mat(name='p_coir'):
    m, t = M.new(name); co = M.coord(t); sp = M.nd(t, 'ShaderNodeSeparateXYZ', {0: co})
    n = M.noise(t, M.nd(t, 'ShaderNodeVectorMath', {0: co, 1: (110, 110, 8)}, operation='MULTIPLY'), 2.0, 4, .7); n2 = M.noise(t, co, 12, 3, .6)
    bd = M.mth(t, 'MAXIMUM', M.mth(t, 'GREATER_THAN', M.mth(t, 'ABSOLUTE', sp.outputs[0]), .43), M.mth(t, 'GREATER_THAN', M.mth(t, 'ABSOLUTE', sp.outputs[1]), .20))
    col = M.mixc(t, n.outputs[0], srgb('#7f5a2c'), srgb('#c39554')); col = M.mixc(t, M.mth(t, 'MULTIPLY', bd, .85), col, srgb('#43301c'))
    col = M.mixc(t, 1.0, col, M.ramp(t, n2, [(.3, (.85, .85, .85)), (.7, (1.05, 1.05, 1.05))]), 'MULTIPLY')
    M.out(t, M.principled(t, color=col, rough=.95, spec=.15, sheen=.4, normal=M.bump(t, n, .7, .006))); return m


def geranium(loc, seed=3, k=1.0):
    """A red geranium: round scalloped leaves in a mound, clusters of red flowers on stalks above them."""
    rng = np.random.default_rng(seed); base = np.array(loc, float); Vs, Ts, Cs = [], [], []; nv = 0
    for i in range(26):
        az = rng.uniform(0, 2 * np.pi); el = R(rng.uniform(8, 72)); d = np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)])
        c = base + [0, 0, .05 * k] + d * rng.uniform(.13, .21) * k; nrm = unit(d + [0, 0, .8]); Rm = S.frame(nrm); rad = rng.uniform(.062, .088) * k
        a = np.linspace(0, 2 * np.pi, 30, endpoint=False); pts = [c]
        for f in (.2, .4, .6, .8, 1.0):
            rr = rad * f * (1 + .07 * np.sin(8 * a + i)); loc_ = np.stack([rr * np.cos(a), rr * np.sin(a), np.full(30, .30 * rad * f * f)], 1); pts.append(c + loc_ @ Rm.T)
        V = np.vstack([pts[0][None]] + pts[1:]); j = np.arange(30); jj = (j + 1) % 30
        T_ = [np.stack([np.zeros(30, int), 1 + j, 1 + jj], 1)] + [P.tris(np.stack([1 + r * 30 + j, 1 + (r + 1) * 30 + j, 1 + (r + 1) * 30 + jj, 1 + r * 30 + jj], 1))[:, ::-1] for r in range(4)]
        ring = np.concatenate([[0], np.repeat([.2, .4, .6, .8, 1.0], 30)]); col = np.where(((ring > .45) & (ring < .75))[:, None], np.array(srgb('#3d5f2c')), np.array(srgb('#55873e')))
        Vs.append(V); Ts.append(np.concatenate(T_) + nv); Cs.append(col); nv += len(V)
    leaves = (np.vstack(Vs), np.vstack(Ts), np.vstack(Cs))
    sV, sT = P.lathe_geo([(.001, -1), (.6, -.8), (.95, -.3), (.95, .3), (.6, .8), (.001, 1)], 10); fl, st = [], []; nv = 0; FV, FT = [], []
    for i in range(5):
        az = R(72 * i + rng.uniform(-20, 20)); top = base + [math.cos(az) * .12 * k, math.sin(az) * .12 * k, (.40 + rng.uniform(0, .10)) * k]
        st.append((base + [0, 0, .12 * k], top))
        for j in range(15):
            u = rng.normal(size=3); u[2] = abs(u[2]) + .3; u = unit(u); p = top + u * .055 * k; Vf = sV * np.array([.024, .024, .012]) * k
            Vf = Vf @ S.frame(u).T + p; FV.append(Vf); FT.append(sT + nv); nv += len(Vf)
    return leaves, (np.vstack(FV), np.vstack(FT)), st


def unit(v):
    v = np.asarray(v, float); return v / max(np.linalg.norm(v), 1e-12)


def front_door(pm, tm, y=.40, colour='#0e6a74', seed=6):
    """Her front door in a small whitewashed wall, its face at y. Returns the root."""
    root = bl.empty('door'); dw, dh, dz = 1.24, 2.60, .20; W, Hh = 3.4, 3.7
    hole = [(-dw / 2 - .02, dz), (dw / 2 + .02, dz), (dw / 2 + .02, dz + dh + .02), (-dw / 2 - .02, dz + dh + .02)]
    fl = flat('door_wall', [(-W / 2, 0), (W / 2, 0), (W / 2, Hh), (-W / 2, Hh)], door_card(dw, dh, dz, seed), (hole,), y); fl.parent = root
    paint = gloss_paint('p_door', colour, wear=0.0); white = M.plain('p_frame', srgb('#f0ede5'), .38, spec=.4, coat=.25, bump_s=.12, scale=3)
    q = bl.bevel_box('door_leaf', (dw, .05, dh), paint, .008, 2, loc=(0, y + .018, dz + dh / 2)); q.parent = root
    for x in (-.23 * dw, .23 * dw):
        for z0, z1 in ((dz + 1.62, dz + 2.42), (dz + .18, dz + 1.38)):
            q = bl.bevel_box('door_panel', (.36 * dw, .016, z1 - z0), paint, .012, 3, loc=(x, y - .010, (z0 + z1) / 2)); q.parent = root
    q = bl.bevel_box('door_rail', (dw * .92, .014, .16), paint, .01, 3, loc=(0, y - .009, dz + 1.50)); q.parent = root
    for s in (-1, 1):
        q = bl.bevel_box('door_jamb', (.11, .075, dh + .10), white, .012, 3, loc=(s * (dw / 2 + .075), y - .022, dz + (dh + .10) / 2)); q.parent = root
    q = bl.bevel_box('door_head', (dw + .36, .085, .13), white, .012, 3, loc=(0, y - .026, dz + dh + .10)); q.parent = root
    q = bl.bevel_box('door_hood', (dw + .46, .14, .045), white, .012, 3, loc=(0, y - .05, dz + dh + .19)); q.parent = root
    br = pm['brass_b']; fz = y - .008
    q = bl.lathe('door_mount', [(.001, 0), (.034, 0), (.030, .018), (.001, .026)], br, seg=32); q.location = (0, fz, dz + 1.92); q.rotation_euler = (R(90), 0, 0); q.parent = root
    q = bl.tube_mesh('door_knocker', [(.075 * math.sin(a), fz - .024 - .006 * math.cos(a), dz + 1.92 - .075 + .075 * math.cos(a)) for a in np.linspace(0, 2 * np.pi, 48, endpoint=False)], .013, br, seg=12, closed=True); q.parent = root
    q = bl.bevel_box('door_letterbox', (.30, .014, .085), br, .006, 2, loc=(0, fz - .004, dz + 1.05)); q.parent = root
    q = bl.bevel_box('door_slot', (.25, .006, .018), pm['japan'], .002, 1, loc=(0, fz - .0115, dz + 1.05)); q.parent = root
    q = bl.lathe('door_knob', [(.001, 0), (.020, 0), (.012, .030), (.030, .052), (.034, .070), (.022, .088), (.001, .092)], br, seg=32); q.location = (dw * .36, fz, dz + 1.22); q.rotation_euler = (R(90), 0, 0); q.parent = root
    bx = dw / 2 + .30
    q = bl.lathe('door_bellplate', [(.001, 0), (.056, 0), (.058, .006), (.052, .013), (.001, .014)], br, seg=40); q.location = (bx, y, dz + 1.40); q.rotation_euler = (R(90), 0, 0); q.parent = root
    q = bl.sculpt('door_bellpush', S.ellip((0, 0, .014), (.024, .024, .014)), (-.03, -.03, -.01), (.03, .03, .04), .0015, pm['ivory']); q.location = (bx, y - .012, dz + 1.40); q.rotation_euler = (R(90), 0, 0); q.parent = root
    st = stone_mat('p_doorstep'); q = bl.bevel_box('door_step', (1.84, .46, .19), st, .03, 3, loc=(0, y - .23, .095)); q.parent = root
    q = bl.bevel_box('door_mat', (1.04, .54, .026), coir_mat(), .008, 2, loc=(0, y - .46 - .34, .013)); q.parent = root
    px, py = -1.14, y - .40; terra = M.plain('p_terracotta', srgb('#b4613a'), .85, bump_s=.3, scale=3)
    q = bl.lathe('door_pot', [(.001, 0), (.112, 0), (.118, .010), (.150, .235), (.170, .238), (.176, .290), (.168, .298), (.150, .298), (.148, .272)], terra, seg=64); q.location = (px, py, 0); q.parent = root
    q = bl.lathe('door_soil', [(.001, .272), (.149, .272)], M.plain('p_soil', srgb('#2e1d12'), .95, bump_s=.6, scale=8), seg=48); q.location = (px, py, 0); q.parent = root
    (lv, lt, lc), (fv, ft), stalks = geranium((px, py, .26), seed)
    q = bl.make_mesh('door_leaves', lv, lt, M.plain('p_leaf', (1, 1, 1), .55, sheen=.3, bump_s=.25, scale=6), cols=lc); q.parent = root
    lm = q.active_material; nt = lm.node_tree; pr = next(n for n in nt.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled'); nt.links.new(M.attr(nt, 'Col'), pr.inputs['Base Color'])
    q = bl.make_mesh('door_flowers', fv, ft, M.plain('p_geranium', srgb('#d3302a'), .5, sss=.2, sheen=.3)); q.parent = root
    for a, b in stalks:
        q = bl.tube_mesh('door_stalk', [tuple(a), tuple((a + b) / 2 + [0, 0, .03]), tuple(b)], .006, M.plain('p_stalk', srgb('#4d7a35'), .6), seg=8); q.parent = root
    return root


def gloss_paint(name, colour, wear=.8, under='#c9a77a'):
    """A front door's gloss paint: one even colour with brush marks in it, rubbed through to pale wood only on its sharp edges."""
    m, t = M.new(name); co = M.coord(t); geo = M.nd(t, 'ShaderNodeNewGeometry'); c0 = srgb(colour)
    edge = M.mth(t, 'MULTIPLY', M.mth(t, 'MULTIPLY', M.maprange(t, geo.outputs['Pointiness'], .52, .58), M.maprange(t, M.noise(t, co, 30, 4, .7).outputs[0], .45, .62)), wear)
    base = M.mixc(t, M.noise(t, co, 3, 3, .5).outputs[0], tuple(c * .90 for c in c0), tuple(min(1, c * 1.08) for c in c0)); col = M.mixc(t, edge, base, srgb(under))
    brush = M.noise(t, M.nd(t, 'ShaderNodeVectorMath', {0: co, 1: (18.0, 18.0, 2.0)}, operation='MULTIPLY'), 1.0, 2, .4)
    M.out(t, M.principled(t, color=col, rough=M.maprange(t, edge, 0, 1, .34, .70), spec=.40, coat=.25, coat_rough=.18, normal=M.bump(t, brush, .025, .004))); return m


# ------------------------------------------------------------------------------------------------ the sign
SIGNS = {'rob8': [('8', .46), ('ROBBERIES', .205)], 'ifnot': [('IF NOT', .25), ('GUILTY…', .25)], 'rob0': [('0', .46), ('ROBBERIES', .205)],
         'fri': [('FRIDAY', .32)], 'fri6': [('FRIDAY', .27), ('6 PM', .27)], 'tue': [('TUESDAY', .26)]}


def sign(tm, which, loc=(0, 0, 0), yaw=0.0, w=1.10, h=.88, card='#cdbb97', ink='#2a0402', gap=.085):
    """The easel (theatre.easel) with one of the six cards, its lines sized one by one so each fills the card."""
    root = T.easel(tm, loc, [' '], w, h, yaw, card=card, ink=ink); c = next(o for o in root.children if o.name.startswith('card'))
    lines = SIGNS[which]; caps = [.70 * s for _, s in lines]; z = (sum(caps) + gap * (len(lines) - 1)) / 2; mt = M.plain('sink_' + which, srgb(ink), .72, spec=.3, bump_s=.2, scale=4)
    for i, (txt, s) in enumerate(lines):
        T.painted_letters(txt, s, mt, c, -.018, z - caps[i] / 2, seed=40 + 7 * i, maxw=w * .82); z -= caps[i] + gap
    return root
