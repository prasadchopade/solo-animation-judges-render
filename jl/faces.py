# The judges' faces: two eyes and a mouth that is one moving line. Drawn with PIL, returned as linear light.
import numpy as np, os
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from .sdf import srgb

FD = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'fonts')
COL = dict(clause='#ffd9a0', chatty='#63ffb9', grock='#ff5140', gem='#5db4ff', mini='#c79bff')
HOT = dict(clause='#fff3dc', chatty='#eafff4', grock='#fff0e6', gem='#eef7ff', mini='#f6efff')


class C:
    """A little canvas in 0..1 units (x right, y down; y is in units of the width)."""

    def __init__(self, w=768, h=768, ss=2):
        self.w, self.h, self.s = w * ss, h * ss, ss
        self.im = Image.new('L', (self.w, self.h), 0); self.d = ImageDraw.Draw(self.im)

    Z = 1.0

    def p(self, q):
        cx, cy = .5, self.h / self.w / 2
        return ((cx + (q[0] - cx) * self.Z) * self.w, (cy + (q[1] - cy) * self.Z) * self.w)

    def line(self, pts, width, v=255):
        P = [self.p(q) for q in pts]; r = width * self.w * self.Z / 2
        self.d.line(P, fill=v, width=int(round(r * 2)), joint='curve')
        for x, y in (P[0], P[-1]):
            self.d.ellipse((x - r, y - r, x + r, y + r), fill=v)

    def ell(self, c, rx, ry=None, v=255):
        ry = rx if ry is None else ry; x, y = self.p(c); a, b = rx * self.w * self.Z, ry * self.w * self.Z
        self.d.ellipse((x - a, y - b, x + a, y + b), fill=v)

    def rr(self, c, hw, hh, r, v=255):
        x, y = self.p(c); self.d.rounded_rectangle((x - hw * self.w * self.Z, y - hh * self.w * self.Z, x + hw * self.w * self.Z, y + hh * self.w * self.Z), r * self.w * self.Z, fill=v)

    def poly(self, pts, v=255):
        self.d.polygon([self.p(q) for q in pts], fill=v)

    def text(self, c, s, size, font='BarlowCondensed-Bold.ttf', v=255, anchor='mm'):
        self.d.text(self.p(c), s, fill=v, font=ImageFont.truetype(os.path.join(FD, font), int(size * self.w * self.Z)), anchor=anchor)

    def arc(self, c, rx, ry, a0, a1, width, v=255, n=40):
        t = np.radians(np.linspace(a0, a1, n)); self.line([(c[0] + rx * np.cos(a), c[1] + ry * np.sin(a)) for a in t], width, v)

    def done(self, col, hot, glow=(.010, .030, .075), ga=(.55, .30, .16), style='oled', back=.010):
        m = self.im.resize((self.w // self.s, self.h // self.s), Image.LANCZOS)
        W = m.width; a = np.asarray(m, float) / 255
        g = sum(k * np.asarray(m.filter(ImageFilter.GaussianBlur(r * W)), float) / 255 for r, k in zip(glow, ga))
        c, h = np.array(srgb(col)), np.array(srgb(hot))
        core = a[..., None] * (c * .35 + h * .65) * 1.0 + g[..., None] * c * .55
        yy, xx = np.mgrid[0:m.height, 0:W]; r2 = ((xx / W - .5) ** 2 + ((yy - m.height / 2) / W) ** 2)
        core = core + c * back * np.exp(-r2 / .10)[..., None]                       # the panel is never fully black
        if style == 'dots':
            n = 72; u = (xx / W * n) % 1 - .5; v = (yy / W * n) % 1 - .5; dot = np.clip(1.15 - np.hypot(u, v) * 2.1, 0, 1) ** .7
            core = core * (.16 + 1.25 * dot[..., None])
        if style == 'crt':
            line = .62 + .38 * np.cos(yy / W * 2 * np.pi * 120); tri = .86 + .14 * np.cos(xx / W * 2 * np.pi * 210)
            core = core * (line * tri)[..., None] * 1.18 + c * .012
        return core.astype(np.float32)


def wave(x0, x1, y, amp, cycles=3.0, bend=0.0, n=60, phase=0.0, jag=0, skew=0.0):
    """The mouth: a line that can smile (bend > 0), shake (amp) and crack (jag)."""
    t = np.linspace(0, 1, n); x = x0 + (x1 - x0) * t
    yb = y + bend * (np.abs(t - .5) * 2) ** 2 * -1 + bend * .0 + skew * (t - .5)
    if jag:
        k = np.linspace(0, 1, jag); z = np.array([(-1) ** i * (1 - .35 * ((i * 7) % 3 == 0)) for i in range(jag)]); z[0] = z[-1] = 0
        return list(zip(x0 + (x1 - x0) * k, np.interp(k, t, yb) + amp * z))
    env = np.sin(np.pi * t) ** .8
    return list(zip(x, yb + amp * env * np.sin(2 * np.pi * cycles * t + phase)))


def clause(e='polite', amp=.0, style='oled', gaze=0.0):
    c = C(704, 928); c.Z = 1.38; y = .52; gx = gaze * .03
    if e == 'polite':
        for s in (-1, 1):
            c.rr((.5 + s * .165 + gx, y), .052, .082, .052); c.arc((.5 + s * .165, y - .155), .095, .045, 200, 340, .020)
        c.line(wave(.33, .67, .80, .012 + amp * .07, 2.5, bend=.030), .026)
    elif e == 'hedge':
        c.rr((.335 + gx, y), .052, .082, .052); c.rr((.665 + gx, y + .02), .052, .046, .040)
        c.arc((.335, y - .20), .105, .060, 195, 345, .022); c.line([(.575, y - .090), (.755, y - .075)], .022)
        c.line(wave(.30, .70, .80, .030 + amp * .07, 3.0, skew=.03), .026); c.text((.765, .745), '1', .075, 'Inconsolata.ttf'); c.text((.815, .745), '2', .075, 'Inconsolata.ttf')
    elif e == 'sorry':
        for s in (-1, 1):
            c.ell((.5 + s * .165 + gx, y + .02), .058, .074); c.ell((.5 + s * .165 + gx + .020, y - .006), .020, v=0); c.line([(.5 + s * .07, y - .165), (.5 + s * .25, y - .105)], .022)
        c.line(wave(.39, .61, .805, .008 + amp * .05, 2, bend=-.035), .026); c.ell((.735, y + .14), .018, .030)
    elif e == 'strict':
        for s in (-1, 1):
            c.rr((.5 + s * .165 + gx, y + .01), .060, .030, .030); c.line([(.5 + s * .075, y - .075), (.5 + s * .255, y - .125)], .026)
        c.line(wave(.36, .64, .80, .004 + amp * .06, 3), .028)
    elif e in ('happy', 'moved'):
        for s in (-1, 1):
            c.arc((.5 + s * .165, y + .035), .085, .085, 205, 335, .034)
        c.line(wave(.31, .69, .80, .006 + amp * .07, 3, bend=.075), .028)
        if e == 'moved': c.ell((.745, y + .10), .022, .036); c.poly([(.733, y + .088), (.757, y + .088), (.745, y + .040)])
    return c.done(COL['clause'], HOT['clause'], style=style)


def chatty(e='hype', amp=.0, style='oled', gaze=0.0):
    c = C(832, 704); c.Z = 1.22; y = .335; gx = gaze * .03
    if e == 'hype':
        for s in (-1, 1):
            c.arc((.5 + s * .170, y + .055), .088, .105, 205, 335, .040)
        c.line(wave(.27, .73, .60, .012 + amp * .09, 2, bend=.115), .040)
    elif e == 'typing':
        for s in (-1, 1):
            c.ell((.5 + s * .170 + gx, y), .056, .076); c.ell((.5 + s * .170 + gx + .02, y - .03), .020, v=0)
        for i, r in enumerate((.030, .042, .030)):
            c.ell((.40 + .10 * i, .60 - (.03 if i == 1 else 0)), r)
    elif e == 'wink':
        c.ell((.33 + gx, y), .060, .082); c.ell((.35 + gx, y - .03), .021, v=0); c.arc((.67, y + .04), .085, .060, 200, 340, .038)
        c.line(wave(.30, .72, .60, .008 + amp * .08, 2, bend=.060, skew=-.085), .040)
    elif e == 'oops':
        for s in (-1, 1):
            c.ell((.5 + s * .170, y), .078, .088); c.ell((.5 + s * .170 + gx, y + .01), .030, .034, v=0)
        c.line(wave(.36, .64, .62, .030 + amp * .05, 3), .036)
    elif e == 'love':
        for s in (-1, 1):
            t = np.linspace(0, 2 * np.pi, 50); x = 16 * np.sin(t) ** 3; yy = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
            c.poly([(.5 + s * .17 + a * .0052, y - b * .0052) for a, b in zip(x, yy)])
        c.line(wave(.30, .70, .60, .008 + amp * .08, 2, bend=.10), .040)
    return c.done(COL['chatty'], HOT['chatty'], style=style)


def _cracks(core, n, seed=11):
    """Cracked glass from one blow at the lower right: straight splinters and a few cross-cracks. The light breaks along them, the edges glint."""
    H, W = core.shape[:2]; s = 3; im = Image.new('L', (W * s, H * s), 0); hi = Image.new('L', (W * s, H * s), 0); d, g = ImageDraw.Draw(im), ImageDraw.Draw(hi); rng = np.random.default_rng(seed); hit = np.array([.845, .845]); rays = []
    for i in range(n):
        an = np.radians((228, 196, 262, 211, 245, 183, 280)[i % 7]); p = hit.copy(); pts = [p.copy()]; L = (.66, .44, .50, .30, .36, .24, .20)[i % 7]; m = 4
        for k in range(m): q = p + np.array([np.cos(an), np.sin(an)]) * L * (.34, .28, .22, .16)[k]; an += rng.normal() * .16; pts.append(q); p = q
        rays.append((np.radians((228, 196, 262, 211, 245, 183, 280)[i % 7]), pts))
        for k in range(m):
            w = (7.5, 5.0, 2.8, 1.3)[k] * W / 768 * s; A, B = pts[k] * W * s, pts[k + 1] * W * s; d.line((*A, *B), fill=255, width=max(1, int(round(w)))); o = np.array([1.5, -1.5]) * s; g.line((*(A + o), *(B + o)), fill=(255, 210, 150, 100)[k], width=max(1, int(round(w * .42))))
    rays.sort(key=lambda r: r[0])
    for (f1, f2) in ((.10, .13), (.21, .18)):                                  # short cracks that join neighbouring splinters
        for (_, r1), (_, r2) in zip(rays[:-1], rays[1:]):
            if rng.random() < (.85 if f1 < .15 else .45):
                u1 = hit + (r1[1] - hit) / np.linalg.norm(r1[1] - hit) * f1; u2 = hit + (r2[1] - hit) / np.linalg.norm(r2[1] - hit) * f2; d.line((*(u1 * W * s), *(u2 * W * s)), fill=255, width=int(2.6 * s * W / 768)); g.line((*(u1 * W * s + s), *(u2 * W * s + s)), fill=150, width=int(1.2 * s * W / 768))
    d.ellipse((*((hit - .012) * W * s), *((hit + .012) * W * s)), fill=255)
    k_ = np.asarray(im.resize((W, H), Image.LANCZOS), float) / 255; h_ = np.asarray(hi.resize((W, H), Image.LANCZOS), float) / 255
    yy, xx = np.mgrid[0:H, 0:W]; sh = np.roll(core, (5, -6), (0, 1)); far = (np.hypot(xx / W - hit[0], yy / W - hit[1]) < .34) & (yy / W > .18 + xx / W * .62); core = np.where((far & (n >= 7))[..., None], sh, core)      # with the last blow one shard slips
    return (core * (1 - .97 * k_)[..., None] + h_[..., None] * np.array([.34, .27, .26])).astype(np.float32)


def grock(e='roast', amp=.0, style='oled', gaze=0.0, cracks=4):
    c = C(768, 768); c.Z = 1.20; y = .40; gx = gaze * .03
    if e == 'roast':
        for s in (-1, 1):
            c.poly([(.5 + s * .075 + gx, y + .075), (.5 + s * .285 + gx, y - .075), (.5 + s * .300 + gx, y + .035), (.5 + s * .165 + gx, y + .105)])
        c.line(wave(.22, .78, .70, .050 + amp * .06, jag=11, bend=.085), .034)
    elif e == 'smirk':
        for s in (-1, 1):
            x = .5 + s * .185 + gx; c.poly([(x + .088 * np.cos(t), y - .005 + .078 * np.sin(t)) for t in np.linspace(0, np.pi, 24)])
        c.line([(.595, .285), (.690, .235), (.790, .255)], .032); c.line([(.215, .325), (.315, .335), (.410, .350)], .032)
        c.line(wave(.25, .76, .685, .0 + amp * .02, bend=.075, skew=.050), .036); c.poly([(.580, .694), (.662, .676), (.634, .780)])
    elif e == 'bored':
        for s in (-1, 1):
            c.rr((.5 + s * .185 + gx, y + .02), .085, .022, .022)
        c.line(wave(.32, .68, .70, .010 + amp * .05, jag=6, skew=.02), .034)
    elif e == 'lol':
        for s in (-1, 1):
            x = .5 + s * .185; c.line([(x - .075, y - .065), (x + .075, y + .065)], .036); c.line([(x - .075, y + .065), (x + .075, y - .065)], .036)
        c.poly([(.24, .62), (.76, .60), (.70, .76), (.50, .83), (.30, .77)]); z = wave(.26, .74, .685, .030, jag=13); c.line(z, .022, v=0)
    elif e == 'shock':
        for s in (-1, 1):
            c.poly([(.5 + s * .075, y + .02), (.5 + s * .19, y - .11), (.5 + s * .305, y + .02), (.5 + s * .19, y + .11)])
            c.ell((.5 + s * .19, y), .026, v=0)
        c.line(wave(.36, .64, .72, .035, jag=7), .032)
    elif e == 'soft':
        for s in (-1, 1):
            c.arc((.5 + s * .185, y + .03), .085, .07, 205, 335, .034)
        c.line(wave(.32, .68, .70, .012 + amp * .05, jag=8, bend=.05), .032)
    elif e == 'hurt':
        for s in (-1, 1):
            x = .5 + s * .185; c.poly([(x + .086 * np.cos(t), y + .010 + .060 * np.sin(t)) for t in np.linspace(0, np.pi, 24)]); c.ell((x - .030, y + .030), .024, v=0)
            c.line([(x - s * .105, y - .100), (x + s * .085, y - .045)], .030)
        c.line(wave(.41, .59, .715, .006 + amp * .04, 2, bend=-.030), .030)
    elif e == 'ten':
        c.text((.5, .50), '10', .62)
    out = c.done(COL['grock'], HOT['grock'], style=style); return _cracks(out, cracks) if cracks else out


def gem(e='wow', amp=.0, style='oled', gaze=0.0):
    c = C(640, 640); c.Z = 1.18; y = .42; gx = gaze * .04
    if e == 'wow':
        for s in (-1, 1):
            c.ell((.5 + s * .165 + gx, y), .092, .105); c.ell((.5 + s * .165 + gx + .03, y - .035), .032, v=0)
        c.ell((.5, .70), .075, .060 + amp * .05); c.ell((.5, .70), .045, .034 + amp * .04, v=0)
    elif e == 'yes':
        for s in (-1, 1):
            c.arc((.5 + s * .165, y + .04), .085, .095, 205, 335, .042)
        c.line(wave(.30, .70, .67, .012 + amp * .08, 2, bend=.10), .042)
    elif e == 'lost':
        for s in (-1, 1):
            c.ell((.5 + s * .165 + .03 * s, y), .070, .070); c.ell((.5 + s * .165 - .03 * s + .03, y + .02 * s), .030, v=0)
        c.line(wave(.34, .66, .69, .028, 2.5), .040); c.text((.82, .25), '?', .26)
    return c.done(COL['gem'], HOT['gem'], style=style)


def mini(e='doubt', amp=.0, style='oled', gaze=0.0):
    c = C(640, 640); c.Z = 1.18; y = .44; gx = gaze * .04
    if e == 'doubt':
        c.rr((.325 + gx, y), .085, .030, .030); c.ell((.675 + gx, y - .01), .070, .075); c.ell((.675 + gx + .02, y - .03), .024, v=0)
        c.line([(.24, y - .085), (.42, y - .055)], .032); c.arc((.675, y - .10), .10, .06, 200, 340, .030)
        c.line(wave(.36, .66, .70, .008 + amp * .06, 2, skew=-.075), .042)
    elif e == 'nope':
        for s in (-1, 1):
            c.rr((.5 + s * .165 + gx, y), .085, .026, .026)
        c.line(wave(.36, .64, .70, .004 + amp * .06, 2, bend=-.06), .042)
    elif e == 'ok':
        for s in (-1, 1):
            c.rr((.5 + s * .165 + gx, y), .060, .055, .050)
        c.line(wave(.36, .64, .69, .006 + amp * .06, 2, bend=.04), .042)
    return c.done(COL['mini'], HOT['mini'], style=style)


SIZE = dict(clause=(704, 928, 1.38), chatty=(832, 704, 1.22), grock=(768, 768, 1.20), gem=(640, 640, 1.18), mini=(640, 640, 1.18))


def words(who, lines, size=.16, tick=False, gap=1.02, y=None):
    """A screen that shows words: the judge's name, or what it heard (with a tick). size is a share of the screen's width."""
    w, h, _z = SIZE[who]; c = C(w, h); mid = h / w / 2 if y is None else y; n = len(lines)
    for i, l in enumerate(lines):
        yy = mid + (i - (n - 1) / 2) * size * gap; t = l.endswith('+'); l = l.rstrip('+').rstrip(); f = ImageFont.truetype(os.path.join(FD, 'BarlowCondensed-Bold.ttf'), int(size * c.w)); tw = f.getlength(l) / c.w; tk = size * .62 if t or (tick and i == n - 1) else 0; x0 = .5 - (tw + (tk + size * .16 if tk else 0)) / 2
        c.text((x0, yy), l, size, anchor='lm')
        if tk: a = x0 + tw + size * .16; c.line([(a, yy + size * .02), (a + tk * .36, yy + size * .26), (a + tk, yy - size * .30)], size * .13)
    return c.done(COL[who], HOT[who])


def ticker(text='1. may contain opinions   2. see footnote 1   3. not a judge   ', w=1024, h=96, col='#ffd9a0', off=0.0, center=False):
    c = C(w, h); sz = h / w * .74
    if center:
        t = text.strip(); tk = t.endswith('+'); t = t.rstrip('+').rstrip(); f = ImageFont.truetype(os.path.join(FD, 'Inconsolata.ttf'), int(sz * c.w)); tw = f.getlength(t) / c.w; tk_w = sz * .55 if tk else 0; k = min(1.0, .90 / (tw + tk_w * 1.4)); sz *= k; tw *= k; tk_w *= k; x = .5 - (tw + tk_w * 1.4) / 2; c.text((x, h / w / 2), t, sz, 'Inconsolata.ttf', anchor='lm')
        if tk: a = x + tw + tk_w * .4; y = h / w / 2; c.line([(a, y + sz * .02), (a + tk_w * .36, y + sz * .24), (a + tk_w, y - sz * .28)], sz * .12)
    else: c.text((-off, h / w / 2), (text * 3), sz, 'Inconsolata.ttf', anchor='lm')
    return c.done(col, '#fff3dc', glow=(.003, .010, .03), back=.02)


CLAUSES = ("The Judge may agree.", "The Judge may also disagree.", "Nothing in clause 2 stops the Judge from agreeing with clause 1.", "A score is not a score until the Judge has said sorry for it.", "Honest means honest, or nearly, or it looked that way from the front.", "The Judge looks at the front.", "Backs are not covered by this agreement.",
           "See clause 7. Nobody does.", "By sitting down you accept that the chair is mostly cushion.", "The Performer shall not perform anything the Judge would have to look up.", "The Judge reserves the right to be right.", "If the Judge is wrong, the Judge was being balanced.", "Footnotes may have footnotes of their own.", "Any moustache is worn at the owner\u2019s risk.",
           "The pins are an audience. Please do not lean on the audience.", "The Judge has read this page. The Judge wrote this page. The Judge would like to apologise for this page.", "No part of clause 17 may be read aloud.", "Gold stars are not legal tender.", "A machine may change its mind, provided it kept a copy.", "The human always has the last word, subject to terms.", "There are terms.",
           "Probably is a whole word and may be used as a whole answer.", "The Judge is not responsible for hair that moves by itself.", "Applause is welcome. Applause is not evidence.", "If you are reading this you are the first.", "Thank you for reading this.", "The Judge did not expect you to get this far and has nothing prepared.", "Please continue anyway.", "This clause is here to keep the others company.",
           "Where the Judge says yes, the Judge means yes, unless the Judge meant it politely.", "A promise is a promise until clause 30.", "The Performer agrees that a raised hand proves there is a hand.", "One hand. The agreement says nothing about the other one.", "The ruler is for measuring. It has measured this page. The page is too long.", "So is this clause.")


def contract(w=1024, h=1024, seed=3, size=.0185, mx=(.045, .965)):
    """A page of real small print (our own jokes), dark ink on white: multiply it onto paper."""
    ss = 2; im = Image.new('L', (w * ss, h * ss), 255); d = ImageDraw.Draw(im); f = ImageFont.truetype(os.path.join(FD, 'Fraunces-Variable.ttf'), int(size * w * ss)); fb = ImageFont.truetype(os.path.join(FD, 'Fraunces-Variable.ttf'), int(size * w * ss)); lh = int(size * h * ss * 1.52); y = int(.018 * h * ss); k = (seed * 7) % len(CLAUSES) if seed != 5 else 0; x0, x1 = int(mx[0] * w * ss), int(mx[1] * w * ss)
    try: fb.set_variation_by_axes([144, 700, 0, 0])
    except Exception: pass
    while y < h * ss - lh:
        n = k % len(CLAUSES) + 1; d.text((x0, y), f'{n}.', fill=34, font=fb); x = x0 + int(.052 * w * ss)
        for t in CLAUSES[k % len(CLAUSES)].split():
            tl = d.textlength(t + ' ', font=f)
            if x + tl > x1: x = x0 + int(.052 * w * ss); y += lh
            d.text((x, y), t, fill=62, font=f); x += tl
        y += int(lh * 1.42); k += 1
    im = im.resize((w, h), Image.LANCZOS); return np.repeat((np.asarray(im, np.float32) / 255)[..., None], 3, 2)
