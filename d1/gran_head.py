# Direction 1, the Friday robber: the grandmother's head. Small and round, apple cheeks, a button nose, a strong little chin,
# laugh lines and crow's feet (she has laughed all her life). Over it, the mask she knitted herself, one of two (Head(E, mask=)):
#   'hood'   a balaclava with a face opening so wide it hides nothing, a hole in the top for her bun, one lilac stripe at the neck;
#   'bandit' a knitted domino mask across her eyes, tied at the back of her head with the ends she never wove in; her silver hair
#            combed back into the bun.
# Big round glasses sit on her nose, outside the mask.
# Head units like Frank's: about 2 tall, centre at the cheekbones, facing -Y. Every expression is a fresh sculpt, and the
# knit is sculpted round each one, so it stretches with her face. Pure numpy: it previews outside Blender.
import numpy as np
from jl import sdf as S, garment as G
from jl.sdf import F, v3, norm

# l = her left = +X (picture right); r = -X
# what a scene can choose before it builds her: the brows (the mask's top edge as two arches that act, and/or a fine silver line
# above it), the mask's pointed ends standing out past her glasses, the mask's wool (raspberry or black)
OPTS = dict(brows='arch', fins=True, wool='rasp', seat=True)   # seat: her glasses pressed onto the knit, not floating off it

NEUTRAL = dict(
    lid_r=.80, lid_l=.78,          # upper lid: 0 shut .. 1 wide open
    low_r=.34, low_l=.32,          # lower lid push (a smile pushes it up)
    brow_r=.22, brow_l=.26,        # brow height
    tilt_r=-.10, tilt_l=-.10,      # brow slant: + inner end down (cross), - inner end up (hopeful, touched)
    open=.0, wide=.0, smile=.55, skew=.05, cheek=.50,
    press=.0,                      # lips pressed together and rolled in
    purse=.0,                      # lips pushed forward and gathered
    puff=.0,                       # cheeks full of a held-in laugh
    chin=.0,                       # the chin pushed up: holding something in
    nose=.0,                       # the nose wrinkled up: a sniff
    squeeze=0, gaze=(0.0, 0.0), teeth=0, tongue=0, glint=0,
    lips=.4,                       # how full her lips are (lipstick needs somewhere to go)
    teethw=1.0)                    # how much of the top row a grin shows

EXPR = dict(
    # the bank: planning it, doing it, the giggle she can't hold, the laugh
    robber=dict(lid_r=.72, lid_l=.66, low_r=.62, low_l=.66, brow_r=.34, brow_l=.40, tilt_r=.62, tilt_l=.55, smile=1.30, wide=.55, open=.11, teeth=1,
                cheek=1.15, skew=.30, gaze=(.0, .05), lips=.85, teethw=.42),
    mischief=dict(lid_r=.76, lid_l=.68, low_r=.50, low_l=.56, brow_r=.02, brow_l=.95, tilt_r=.70, tilt_l=-.20, purse=.70, smile=.80, skew=1.0, wide=-.25,
                  cheek=.80, gaze=(.72, .05)),
    giggle=dict(squeeze=1, lid_r=.0, lid_l=.0, low_r=1.15, low_l=1.15, brow_r=.70, brow_l=.74, tilt_r=-.55, tilt_l=-.52, press=1.0, smile=1.0, wide=.35,
                cheek=1.25, puff=.60, chin=.35, skew=.12),
    laugh=dict(squeeze=1, lid_r=.0, lid_l=.0, low_r=1.15, low_l=1.15, brow_r=.78, brow_l=.82, tilt_r=-.10, tilt_l=-.08, open=.90, wide=.85, smile=1.30,
               cheek=1.30, teeth=1, tongue=1, skew=-.04),
    # with the officer
    caught=dict(lid_r=.78, lid_l=.80, low_r=.50, low_l=.48, brow_r=.95, brow_l=1.0, tilt_r=-1.10, tilt_l=-1.05, smile=.60, wide=-.15, open=.0, teeth=0,
                press=.35, skew=-.45, cheek=.85, gaze=(-.70, -.08), lips=.6),
    tease=dict(lid_r=.52, lid_l=.60, low_r=.66, low_l=.72, brow_r=.15, brow_l=1.20, tilt_r=.60, tilt_l=-.30, smile=.95, wide=.10, skew=1.15, open=.0, teeth=0,
               cheek=1.0, gaze=(.30, .0), lips=.7),
    sniff=dict(lid_r=.20, lid_l=.18, low_r=.24, low_l=.24, brow_r=1.0, brow_l=1.10, tilt_r=.0, tilt_l=.0, smile=.15, press=.65, nose=1.0, cheek=.45,
               gaze=(.0, -.30), chin=.25, skew=.25),
    # the Fridays
    wait=dict(lid_r=1.0, lid_l=1.0, low_r=.25, low_l=.25, brow_r=1.05, brow_l=1.10, tilt_r=-.55, tilt_l=-.52, smile=.38, cheek=.50, gaze=(.80, .05), lips=.6),
    empty=dict(lid_r=.58, lid_l=.58, low_r=.36, low_l=.36, brow_r=.50, brow_l=.52, tilt_r=-.55, tilt_l=-.50, smile=.22, press=.95, cheek=.35, chin=.10,
               gaze=(.0, -.55), lips=.7),
    curtsy=dict(lid_r=.80, lid_l=.80, low_r=.52, low_l=.52, brow_r=.58, brow_l=.58, tilt_r=-.22, tilt_l=-.22, smile=.80, wide=.15, cheek=.80,
                gaze=(.0, .10)),                                      # she curtsies to you: the one face that looks straight at you
    # at her door
    oh=dict(lid_r=1.08, lid_l=1.09, low_r=.0, low_l=.0, brow_r=1.10, brow_l=1.10, tilt_r=-.10, tilt_l=-.08, open=.48, wide=-.85, purse=.60, smile=.0, cheek=.10),
    moved=dict(lid_r=.92, lid_l=.90, low_r=.66, low_l=.66, brow_r=1.0, brow_l=1.05, tilt_r=-1.45, tilt_l=-1.40, press=1.0, chin=1.0, smile=.40, nose=.75,
               cheek=.85, glint=1, gaze=(-.04, .10), lips=.6),
)

# how she holds her head for each face: degrees about X (minus = chin up), Y (roll), Z (turn to her left)
POSE = dict(neutral=(-5, 2, 3), robber=(-17, 4, 6), mischief=(8, -9, -14), giggle=(14, 11, -4), laugh=(-20, -5, 4), caught=(16, 12, 10),
            tease=(-6, -12, 10), sniff=(-22, 6, -20), wait=(-6, 3, 24), empty=(9, -3, 30), curtsy=(15, -13, 3), oh=(-7, 0, -2), moved=(-20, 8, 7))


def expr(name, **kw):
    e = dict(NEUTRAL); e.update(EXPR.get(name, {}) if isinstance(name, str) else name); e.update(kw)
    return e


EYE_R = .166
EYE = {'r': v3(-.287, -.558, .185), 'l': v3(.282, -.554, .193)}         # bright, set wide, not quite level

GAP, MT = .006, .044                 # the knit sits a whisker off the skin; how thick it is
ROLL_R, ROLL_H = .036, .030          # the rolled edge round the holes: its radius, and its centre's height above the skin
OC = v3(0, .32, -.02)                # the face opening is drawn in angles seen from here
QG, QN = 1.3, 521                   # the grid the opening's distance is kept on
KC = v3(0, .05, .18)                 # the knit's rows and columns are counted from here
GAUGE = 2 * np.pi * .72 / 68         # 68 stitches round her head
BUN_D = norm((0, .45, 1))            # where the bun comes out
BUN_C = v3(0, .05, .20)
BUN_A = .44                          # the hole's size, as an angle from BUN_C
HAIR_T = .040                        # how far her combed hair stands off her scalp (the bandit look): soft, with some volume
CORD_R = .027                        # the mask's knitted ties


def snap(f, pts, it=10, off=0.0):
    """Put points on a surface (or off above it)."""
    p = np.asarray(pts, np.float32).copy()
    for _ in range(it):
        p = p - S.grad(f, p, .004) * (f(p) - F(off))[:, None]
    return p


def q_of(P):
    """Angular map of the face as seen from OC: (across, up), about one head unit per radian."""
    d = P - OC
    return np.stack([np.arctan2(d[:, 0], -d[:, 1]), np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1]))], 1)


def knit_uv(P):
    """Knitted in the round: u = round the head (columns), v = up (rows). Hand-knitted, so the rows wander."""
    d = P - KC
    u = .72 * np.arctan2(d[:, 0], -d[:, 1]); v = .70 * np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1]))
    u = u + .010 * S.fbm(P * 2.3, 2, 41)
    v = v + .014 * np.sin(u * 2.1 + .7) + .010 * S.fbm(P * 1.7, 2, 43) + .010 * np.sin(u * 5.3 + 1.9)
    return np.stack([u, v], 1)


def knit_cells(uv, g=GAUGE):
    """For each point: the V stitch's height (0..1) and which row it belongs to."""
    u, v = uv[:, 0] / g, uv[:, 1] / (g * .72)
    c = u - np.floor(u) - .5; row = v + np.abs(c) * 1.15; r = row - np.floor(row) - .5
    leg = np.clip(1 - (np.abs(np.abs(c) - .25) / .25) ** 2, 0, 1) * np.clip(1 - (np.abs(r) / .52) ** 2.2, 0, 1)
    return leg ** .7, np.floor(row).astype(int), np.floor(u).astype(int)


class Head:
    def __init__(self, E, mask='hood', lazy=False):
        """lazy: leave the mask and the glasses for finish() (a picture that reuses them never needs them worked out)."""
        self.E = e = E; self.kind = mask; self._done = False
        ck, sm, oc = e['cheek'], e['smile'], e['open']
        smp = max(sm, 0)
        # ---------------------------------------------------------------- the masses (the knit follows these)
        u = S.union(S.ellip((0, .05, .20), (.715, .665, .615)), S.ellip((0, -.04, -.25), (.720 + .02 * smp, .655, .56)), k=.45)
        u = S.union(u, S.ellip((0, -.16, -.50 - .15 * oc), (.52, .52, .30)), k=.22)                       # the jaw drops when she opens
        pf = e['puff']
        for s, o in ((-1, .0), (1, .012)):
            u = S.union(u, S.ellip((s * (.358 + .02 * ck + .03 * pf), -.552 - .05 * ck - .02 * pf, -.125 + .10 * ck + o - .03 * pf),
                                   (.255 + .02 * ck + .05 * pf, .240 + .02 * pf, .225 + .02 * ck + .03 * pf)), k=.18)          # apple cheeks
            u = S.union(u, S.ellip((s * .47, -.34, -.48 - .05 * oc), (.26 + .04 * pf, .30, .25)), k=.20)                 # soft jowls
        ch = e['chin']
        u = S.union(u, S.ellip((0, -.600 - .03 * ch, -.700 - .22 * oc + .035 * ch), (.190, .170, .155)), k=.13)       # a strong little chin
        u = S.union(u, S.ellip((0, -.30, -.82 - .12 * oc), (.43, .36, .22)), k=.16)
        for s, b in ((-1, e['brow_r']), (1, e['brow_l'])):
            z0 = .425 + .09 * b
            u = S.union(u, S.tube([(s * .11, -.630, z0 - .02), (s * .29, -.640, z0 + .025), (s * .49, -.50, z0 - .03)], [.062, .070, .05]), k=.12)
        neck = S.cone((0, .12, -.55), (0, .17, -1.55), .39, .37)
        self.scalp = S.union(u, neck, k=.16)                                                                       # no ears: her hair lies on this
        for s in (-1, 1):
            u = S.union(u, S.ellip((s * .70, .08, .02), (.10, .17, .24), S.euler(0, s * 10, s * 18)), k=.10)         # ears, only bumps under the hood
        u = S.union(u, neck, k=.16)
        self.under = u
        base = u if mask == 'hood' else S.union(self.scalp, *self._ears(), k=.07)
        # ---------------------------------------------------------------- eyes: sockets, bags, the hooded fold
        for k, c in EYE.items():
            base = S.sub(base, S.ellip(c + v3(0, -.13, .0), (.185, .155, .168)), k=.12)
        for k, c in EYE.items():
            s = -1 if k == 'r' else 1
            base = S.union(base, S.tube([c + v3(-.14, -.05, -.165), c + v3(0, -.105, -.205), c + v3(.14, -.05, -.165)], [.020, .030, .020]), k=.07)
            hood = .30 * (1 - min(e['brow_' + k], 1)) + .25
            base = S.union(base, S.tube([c + v3(-s * .13, -.08, .155), c + v3(0, -.12, .188 - .01 * hood), c + v3(s * .165, -.06, .135 - .02 * hood)],
                                        [.014, .021, .016]), k=.05)
        # ---------------------------------------------------------------- the button nose
        nw = e['nose']
        tip = v3(.008, -.950 - .01 * nw, -.030 + .03 * nw)
        base = S.union(base, S.tube([(0, -.655, .185), (0, -.740, .100), (.004, -.845, .020), tip], [.042, .056, .090, .128], k=.03), k=.07)
        base = S.union(base, S.ellip(tip, (.148, .134, .134)), k=.05)
        for s in (-1, 1):
            base = S.union(base, S.ellip((s * (.128 + .02 * nw) + .006, -.835, -.100 + .028 * nw), (.092, .100, .078)), k=.05)
            base = S.sub(base, S.ellip((s * .074 + .006, -.915, -.168 + .022 * nw), (.040, .050, .035)), k=.03)
        if nw > .2:                                                    # bunny lines on the bridge
            for s in (-1, 1):
                ln = snap(base, [(s * .055, -.725, .14), (s * .088, -.75, .08)])
                base = S.sub(base, S.tube(ln, .007), k=.02 * min(1, nw * 1.3))
        # ---------------------------------------------------------------- round the mouth
        pr, pu = e['press'], e['purse']
        base = S.union(base, S.ellip((0, -.645 - .03 * pu, -.370 + .02 * sm), (.340 + .03 * e['wide'] - .06 * pu, .165, .170)), k=.12)
        # laugh lines: from the nose's wings round the corners of the mouth, deeper the more she smiles
        for s in (-1, 1):
            wd = .03 * e['wide'] + .02 * ck
            pts = snap(base, [(s * (.150 + .01 * ck), -.870, -.100), (s * (.250 + wd), -.825, -.215 + .02 * ck), (s * (.300 + wd), -.780, -.340 + .03 * smp),
                              (s * (.300 + wd), -.735, -.440 + .04 * smp - .10 * oc)])
            r = .008 + .009 * smp + .005 * ck
            base = S.sub(base, S.tube(pts, [r * .6, r, r * .8, r * .25]), k=.05)
        # crow's feet: three little fans at the outer corners, deeper with a smile
        cf = .45 + .55 * min(1, max(ck, e['low_r'], e['low_l'], 0))
        for k, c in EYE.items():
            s = -1 if k == 'r' else 1
            for j, dz in enumerate((.060, .0, -.064)):
                pts = snap(base, [c + v3(s * .190, .050, dz * .35), c + v3(s * .265, .115, dz * .9 + .004), c + v3(s * .335, .190, dz * 1.5 + .01)])
                base = S.sub(base, S.tube(pts, [.003, .0062 * cf, .002]), k=.018)
            if ck > .5:                                                # and the smile crease under the eye
                pts = snap(base, [c + v3(-s * .07, -.100, -.225), c + v3(s * .05, -.105, -.235), c + v3(s * .18, -.045, -.195)])
                base = S.sub(base, S.tube(pts, [.003, .007 * (ck - .5), .003]), k=.025)
        # fine lines above the top lip (she has puckered it a lot)
        for j, x in enumerate((-.11, -.05, .05, .11)):
            pts = snap(base, [(x, -.81, -.265), (x * 1.05, -.82, -.325)])
            base = S.sub(base, S.tube(pts, [.0015, .0025 + .004 * pu]), k=.012)
        # ---------------------------------------------------------------- the mouth
        wd = e['wide']; sk = e['skew'] * .07
        w = .205 + .095 * wd + .035 * smp - .08 * pu - .02 * pr
        mz = -.420 - .03 * oc
        my = -.815 - .035 * pu
        cl = v3(w + sk, my + .085 + .03 * abs(wd) + .02 * pu, mz + .075 * sm + .035 * e['skew'])
        cr = v3(-w + sk, my + .085 + .03 * abs(wd) + .02 * pu, mz + .075 * sm - .035 * e['skew'])
        lowz = mz - .022 - .290 * oc - .020 * smp - .03 * pu * oc
        low = v3(sk, my - .006 + .03 * oc, lowz)
        upz = mz + .010 + .060 * oc * (1 - .5 * pu)
        up = v3(sk * .8, my - .012, upz)
        self.low_pts = S.bez(cr, low * 2 - (cr + cl) / 2, cl, n=14)
        self.up_pts = S.bez(cr, up * 2 - (cr + cl) / 2, cl, n=14)
        thin = 1 - .65 * pr
        tt = np.linspace(0, 1, 14)
        if oc > .03:
            poly = np.vstack([self.up_pts[:, [0, 2]] + [0, -.012], self.low_pts[::-1][:, [0, 2]] + [0, .010]]).astype(np.float64)
            yc = my + .17

            def hole(P, poly=poly, yc=yc):
                d = G.polydist(P[:, [0, 2]].astype(np.float64), poly).astype(F); ey = np.abs(P[:, 1] - F(yc)) - F(.19)
                return (np.minimum(np.maximum(d, ey), 0) + np.sqrt(np.maximum(d, 0) ** 2 + np.maximum(ey, 0) ** 2)).astype(F)
            base = S.sub(base, hole, k=.030); self.hole = hole
        else:
            seam = S.bez(cr, v3(sk, my - .045, mz - .005 - .02 * sm), cl, n=12)
            base = S.sub(base, S.tube(seam, .010 + .006 * pr), k=.035 + .015 * pr); self.hole = None
        fl = 1 + .55 * e.get('lips', .4)                                # fuller lips: the lipstick reads, the teeth don't read as a moustache
        lr = [(.019 + .023 * np.sin(np.pi * t)) * thin * fl + .03 * pu * np.sin(np.pi * t) for t in tt]
        ur = [(.014 + .018 * np.sin(np.pi * t) - .005 * np.sin(np.pi * t) ** 8) * thin * fl + .026 * pu * np.sin(np.pi * t) for t in tt]
        lc, uc = self.low_pts + v3(0, 0, -.026), self.up_pts + v3(0, -.004, .018 - .010 * (fl - 1))
        self.lip_tubes = [(np.asarray(lc, np.float32), np.asarray(lr, np.float32)), (np.asarray(uc, np.float32), np.asarray(ur, np.float32))]   # for neat lipstick
        lowlip = S.tube(lc, lr)
        uplip = S.tube(uc, ur)
        base = S.union(base, lowlip, k=.030)
        base = S.union(base, uplip, k=.026)
        # the dip between the lower lip and the chin
        dz_ = lowz - .100 - .02 * ch
        base = S.sub(base, S.tube(snap(base, [(-.15, -.770, dz_ + .01), (0, -.795, dz_), (.15, -.770, dz_ + .01)]), [.012, .020 - .008 * ch, .012]), k=.05)
        if ch > 0:                                                    # a chin that's holding something in
            base = S.disp(base, lambda P: -.014 * ch * S.fbm(P * 11, 2, 4) * np.exp(-((P - v3(.0, -.72, -.70 - .22 * oc)) ** 2).sum(1) / .022))
        # ---------------------------------------------------------------- eyelids: shells round the eyeball, cut by tilted planes
        self.lid_planes = {}
        for k, c in EYE.items():
            o = e['lid_' + k]; lo = e['low_' + k]; s = -1 if k == 'r' else 1
            ang = np.radians(-58 * (1 - o) + 47 * o)
            tilt = e['tilt_' + k]
            n = S.euler(0, -s * (tilt * 16 + 5), 0) @ v3(0, np.sin(ang), np.cos(ang)); n = norm(n)
            sh = S.shell(S.sphere(c, EYE_R + .044), .042)
            up_l = S.inter(sh, S.halfspace(-n, float(-(c @ n))), k=.026)
            up_l = S.inter(up_l, S.sphere(c, EYE_R + .06), k=0)
            angl = np.radians(-46 + 50 * lo)
            m = S.euler(0, s * 6, 0) @ v3(0, -np.sin(angl), -np.cos(angl)); m = norm(m)
            lw = S.inter(S.shell(S.sphere(c, EYE_R + .040), .038), S.halfspace(-m, float(-(c @ m))), k=.022)
            lids = S.union(up_l, lw, k=.010)
            self.lid_planes[k] = (n, m)
            lids = S.inter(lids, S.halfspace((0, 1, 0), float(c[1]) + .10))
            base = S.union(base, lids, k=.026)
            base = S.sub(base, S.sphere(c, EYE_R + .003))
        self.f = base
        self.mouth = (w, mz, lowz, sk, my, upz)
        if not lazy: self.finish()

    def finish(self):
        if self._done: return self
        self._done = True
        if self.kind == 'hood': self._mask()
        elif self.kind == 'none': self._bare()
        else: self._bandit()
        self._glasses(); return self

    def _bare(self):
        """mask='none': no mask, no ties (at her own door she's just herself); the glasses rest on her face and hair."""
        hair = lambda P: self.scalp(P) - F(HAIR_T) * np.clip(self.hair_w(P) / .04 + .5, 0, 1).astype(F)
        self.solid = lambda P: np.minimum(self.f(P), hair(P)); self.solid_g = self.solid; self.mask_solid = self.f

    # ==================================================================== the balaclava
    def _mask(self):
        e = self.E; oc = e['open']; ck = e['cheek']; wd = e['wide']
        br, bl_ = e['brow_r'], e['brow_l']
        # the face opening, as angles from OC: two big eye holes and a mouth hole that ran into each other
        def side(b, big):                                             # one side, top centre to bottom centre; x >= 0
            return [(0.00, .550 + .05 * (br + bl_)), (.12, .610 + .10 * b), (.27, .655 + .11 * b), (.44, .630 + .09 * b), (.60 + big, .535 + .05 * b),
                    (.74 + big, .38), (.835 + big, .19), (.860 + big, .00), (.805 + big * .5, -.100 + .02 * ck), (.800, -.220),
                    (.735 + .02 * wd, -.330 - .05 * oc), (.600 + .02 * wd, -.470 - .13 * oc), (.43, -.610 - .20 * oc), (.24, -.715 - .25 * oc),
                    (0.00, -.760 - .26 * oc)]
        lh, rh = side(bl_, 0), side(br, .018)                       # her right eye hole came out a bit bigger
        ring = np.array(lh + [(-x, z) for x, z in rh[-2:0:-1]], float)
        out = G.smooth_poly(ring, 6)
        t = np.linspace(0, 2 * np.pi, len(out), endpoint=False)
        out = out + np.stack([.008 * np.sin(t * 7 + .4), .006 * np.sin(t * 5 + 1.3)], 1)        # hand-made: never quite smooth
        self.outline = out.astype(np.float64)
        # its distance, worked out once on a grid of angles and looked up after that
        qs = np.linspace(-QG, QG, QN); QX, QZ = np.meshgrid(qs, qs, indexing='ij')
        grid = G.polydist(np.stack([QX.ravel(), QZ.ravel()], 1), self.outline).reshape(QN, QN).astype(F)

        def cut(P):
            q = (q_of(P) + QG) * ((QN - 1) / (2 * QG)); q = np.clip(q, 0, QN - 1.001)
            i = q.astype(np.int32); f = (q - i).astype(F); x, z = i[:, 0], i[:, 1]
            a = grid[x, z] * (1 - f[:, 1]) + grid[x, z + 1] * f[:, 1]; b = grid[x + 1, z] * (1 - f[:, 1]) + grid[x + 1, z + 1] * f[:, 1]
            return (a * (1 - f[:, 0]) + b * f[:, 0]).astype(F)
        # the hole in the top, for the bun
        def hole(P):
            d = P - BUN_C; L = S._len(d); a = np.arccos(np.clip((d @ BUN_D) / L, -1, 1))
            return ((a - BUN_A) * L).astype(F)
        self.cut, self.top = cut, hole
        holes = lambda P: np.minimum(cut(P), hole(P))
        u = self.under

        def knit(P, hollow=True):
            uu = u(P); ho = holes(P); rr = np.where(hole(P) < cut(P), F(ROLL_R * 1.35), F(ROLL_R))
            solid = S.smax(uu - F(GAP + MT), -ho, .006)
            body = np.maximum(solid, -(uu - F(GAP))) if hollow else solid          # the knit is MT thick
            roll = np.sqrt(ho ** 2 + (uu - F(GAP + ROLL_H)) ** 2) - rr              # a round rolled edge along each hole, lying on the skin
            return S.smin(body, roll, .014)
        self.mask = knit
        self.mask_solid = lambda P: knit(P, False)                    # for things that rest on it
        self.solid = lambda P: np.minimum(self.f(P), knit(P, False))
        self.holes = holes

    def knit_uv(self, P):
        return knit_uv(P) if self.kind == 'hood' else q_of(P) * F(.95)          # the domino mask was knitted flat, in rows across

    def knit_disp(self, P, N):
        """V stitches on the outside of the knit, ribs on the rolled edges, and the lumps of a home-made thing."""
        if self.kind != 'hood': return self._band_disp(P, N)
        h, row, col = knit_cells(knit_uv(P))
        out = np.clip((N * S.grad(self.under, P, .01)).sum(1) * 2, 0, 1)              # outside only, so it never touches her skin
        d = .0105 * (h - .38)
        tc, ct = self.top(P), self.cut(P)
        rim = np.clip(1 - np.minimum(np.abs(tc), np.abs(ct)) / .048, 0, 1)
        q = q_of(P); ph = np.arctan2(q[:, 1] - .0, q[:, 0])
        d2 = P - BUN_C; e2 = np.cross(BUN_D, (1, 0, 0)); tp = np.arctan2(d2 @ e2, d2[:, 0])
        rib = .0085 * np.sin(np.where(np.abs(tc) < np.abs(ct), tp * 40, ph * 104)) ** 2
        d = d * (1 - rim) + rib * rim
        az = np.arctan2(P[:, 0], -P[:, 1]); z = P[:, 2]                # where it bunches round her neck
        bunch = np.clip((-.42 - z) / .18, 0, 1) * np.clip(1 - np.abs(z + .92) / .42, 0, 1) * np.clip((np.abs(az) - 1.2) / .6, 0, 1)
        d = d + .016 * bunch * np.sin(z * 34 + .8 * np.sin(az * 3 + 1.0) + .5 * S.fbm(P * 2, 2, 55)) * (1 - rim)
        return ((d + .010 * S.fbm(P * 2.6, 2, 51) + .004 * S.fbm(P * 7, 2, 53)) * out).astype(F)

    def mask_paint(self, P, N):
        h, row, col = knit_cells(self.knit_uv(P))
        rasp = np.array(S.srgb('#c8336a' if OPTS.get('wool', 'rasp') != 'black' else '#211f24')); lilac = np.array(S.srgb('#b4a0db'))
        c = np.tile(rasp, (len(P), 1))
        if self.kind == 'hood':
            stripe = (row >= STRIPE[0]) & (row < STRIPE[1])
            c[stripe] = lilac
        rng = np.random.default_rng(3); jit = rng.normal(size=4096) * .045
        c = c * (1 + jit[(row * 131 + col * 31) % 4096][:, None])                            # one stitch a shade off the next
        c = c * (.80 + .22 * h[:, None])                                                         # deep between the stitches
        c = c * (1 + .06 * S.fbm(P * 3, 2, 57)[:, None])
        return np.clip(c, 0, 1)

    # ==================================================================== the bandit mask
    def _ears(self):
        """Her own ears, out in the open: smaller and closer to the head than Frank's."""
        out = []; k_ = .80
        for s, zz, tw in ((-1, .02, 0), (1, .00, 5)):
            R = S.euler(0, s * 10, s * (20 + tw)); c = v3(s * .690, .075, zz)
            ear = S.ellip(c, (.085 * k_, .235 * k_, .300 * k_), R)
            ear = S.union(ear, S.ellip(c + R @ v3(s * .01 * k_, -.06 * k_, -.235 * k_), (.075 * k_, .125 * k_, .135 * k_), R), k=.08)
            ear = S.sub(ear, S.ellip(c + R @ v3(s * .085 * k_, -.045 * k_, .02 * k_), (.075 * k_, .145 * k_, .195 * k_), R), k=.05)
            rim = [c + R @ v3(s * .055 * k_, .235 * k_ * np.sin(a) * .88, .300 * k_ * np.cos(a) * .92) for a in np.radians(np.linspace(-70, 165, 14))]
            ear = S.union(ear, S.tube(rim, .032), k=.04)
            ear = S.union(ear, S.ellip(c + R @ v3(s * .060 * k_, -.150 * k_, -.035 * k_), (.034, .042, .062), R), k=.035)
            out.append(ear)
        return out

    def pearls(self):
        """Where her pearl earrings hang: just under each lobe, a touch out from it."""
        out = []; k_ = .80
        for s, zz, tw in ((-1, .02, 0), (1, .00, 5)):
            R = S.euler(0, s * 10, s * (20 + tw)); c = v3(s * .690, .075, zz)
            lobe = c + R @ v3(s * .03 * k_, -.06 * k_, -.235 * k_)
            out.append(snap(self.f, [lobe + v3(s * .04, -.01, -.05)], off=.030)[0])
        return out

    def _bandit(self):
        """A domino mask she knitted: a band across her brows and eyes, two big eye holes, rolled edges, ties at the wing tips.
        It covers her brows, so it rides with them: brows up, the mask goes up; brows knit, the holes tilt."""
        e = self.E; br, bl_ = e['brow_r'], e['brow_l']; tr, tl_ = e['tilt_r'], e['tilt_l']

        A_ = 1.0 if OPTS.get('brows') in ('arch', 'both') else .55     # how hard the top edge acts as her brows

        def side(b, t, big):                                          # x >= 0: top centre, inner brow, the arch, the wing, under the eye, the nose
            return [(0.00, .600 + A_ * (.10 * (br + bl_) - .10 * (tr + tl_))), (.13, .665 + A_ * (.22 * b - .20 * t)), (.30, .738 + A_ * (.24 * b - .06 * t)),
                    (.48, .708 + A_ * (.18 * b + .08 * t)), (.66, .600 + .10 * b + .08 * t), (.84 + big, .500 + .04 * b + .03 * t), (.950 + big, .450 + .02 * b),
                    (.930 + big, .360), (.80, .200), (.64, .060), (.48, -.035), (.33, -.095), (.20, -.050), (.10, .040), (0.00, .075)]
        lh, rh = side(bl_, tl_, 0), side(br, tr, .015)
        self.brow_top = {'l': np.array(lh[:6], float), 'r': np.array(rh[:6], float) * [-1, 1]}   # its top edge over each eye (q), for the brow line
        ring = np.array(lh + [(-x, z) for x, z in rh[-2:0:-1]], float)
        out = G.smooth_poly(ring, 6); t = np.linspace(0, 2 * np.pi, len(out), endpoint=False)
        out = out + np.stack([.006 * np.sin(t * 7 + .4), .005 * np.sin(t * 5 + 1.3)], 1)        # hand-made
        self.outline = out.astype(np.float64)
        qs = np.linspace(-QG, QG, QN); QX, QZ = np.meshgrid(qs, qs, indexing='ij'); QQ = np.stack([QX.ravel(), QZ.ravel()], 1)
        band = G.polydist(QQ, self.outline).reshape(QN, QN)
        # the eye holes: big ovals round her eyes, lifted and tilted by her brows
        hole = np.full(QN * QN, 9.0)
        for k, c in EYE.items():
            s = -1 if k == 'r' else 1; b, tl = e['brow_' + k], e['tilt_' + k]
            qc = q_of(c[None])[0].astype(float) + np.array([s * .012, .012 + .055 * b])
            a = -s * .22 * tl; ca, sa = np.cos(a), np.sin(a)
            d = QQ - qc; dx = d[:, 0] * ca + d[:, 1] * sa; dz = -d[:, 0] * sa + d[:, 1] * ca
            rx, rz = .262 + (.012 if k == 'r' else 0), .255 + .03 * b
            hole = np.minimum(hole, (np.sqrt((dx / rx) ** 2 + (dz / rz) ** 2) - 1) * min(rx, rz))
        grid = np.maximum(band, -hole.reshape(QN, QN)).astype(F)    # inside the band and outside the holes: negative

        def region(P):
            q = (q_of(P) + QG) * ((QN - 1) / (2 * QG)); q = np.clip(q, 0, QN - 1.001)
            i = q.astype(np.int32); f = (q - i).astype(F); x, z = i[:, 0], i[:, 1]
            a = grid[x, z] * (1 - f[:, 1]) + grid[x, z + 1] * f[:, 1]; b = grid[x + 1, z] * (1 - f[:, 1]) + grid[x + 1, z + 1] * f[:, 1]
            r = (a * (1 - f[:, 0]) + b * f[:, 0]).astype(F)
            return np.where(P[:, 1] < OC[1], r, F(1.0))
        self.band_region = region
        nose = S.tube([(0, -.655, .185), (0, -.740, .100), (.004, -.845, .020)], [.042, .056, .090], k=.03)
        form = S.union(self.under, nose, k=.07); self.band_form = form

        mt, rr, rh = .030, .026, .020                                 # knitted finer than the hood: it sits under her glasses

        def knit(P, hollow=True):
            uu = form(P); rg = region(P)
            solid = S.smax(uu - F(GAP + mt), rg, .005)
            body = np.maximum(solid, -(uu - F(GAP))) if hollow else solid
            roll = np.sqrt(rg ** 2 + (uu - F(GAP + rh)) ** 2) - F(rr)
            return S.smin(body, roll, .010)
        plain = knit
        self.mask_solid = lambda P: plain(P, False)                   # (the glasses rest on this: no wings)
        hair = lambda P: self.scalp(P) - F(HAIR_T) * np.clip(self.hair_w(P) / .04 + .5, 0, 1).astype(F)
        self.solid = lambda P: np.minimum(np.minimum(self.f(P), plain(P, False)), hair(P))
        self.solid_g = lambda P: np.minimum(np.minimum(self.f(P), plain(P, False) + F(.016)), hair(P))   # the knit squashes a little under her rims
        if OPTS.get('fins', True):                                    # its pointed ends: flat knitted wings standing out past her glasses
            fins = []
            for s in (-1, 1):
                p0 = self.onq((s * .80, .43), form, GAP + mt)
                path = [p0 - v3(s * .10, 0, .02), p0, p0 + v3(s * .17, .03, .07), p0 + v3(s * .36, .05, .15)]
                cy = float(p0[1]) + .01
                tube = S.tube(path, [.115, .110, .070, .010])

                def fin(P, tube=tube, cy=cy):
                    Q = P.copy(); Q[:, 1] = F(cy) + (P[:, 1] - F(cy)) * F(2.8); return (tube(Q) / F(1.6)).astype(F)
                fins.append(fin)
            knit = lambda P, hollow=True, plain=plain, fins=fins: S.smin(plain(P, hollow), np.minimum(fins[0](P), fins[1](P)), .035)
        self.mask = knit
        self._ties()

    def mask_fuzz_roots(self, n, seed=171):
        """Where the mask's stray fibres grow: points fixed in the mask's own angles (q), found on its outer surface by a ray from OC, so
        fibre i sits on the same stitch whatever her face does (a fresh scatter on each rebuilt mesh would swarm in motion)."""
        rng = np.random.default_rng(seed); m = int(n * 1.8)
        q = np.stack([rng.uniform(-1.30, 1.30, m), rng.uniform(-.40, 1.10, m)], 1); lottery = rng.random(m)
        dr = np.stack([np.sin(q[:, 0]) * np.cos(q[:, 1]), -np.cos(q[:, 0]) * np.cos(q[:, 1]), np.sin(q[:, 1])], 1).astype(F)
        ts = np.linspace(1.7, .2, 160).astype(F); hit = np.full(m, -1.0, np.float32)
        for c0 in range(0, m, 2000):                                    # march in from outside; the first step inside is the outer surface
            d_ = dr[c0:c0 + 2000]; Pq = (OC[None, None] + ts[None, :, None] * d_[:, None]).reshape(-1, 3).astype(F)
            inside = (self.mask(Pq) < 0).reshape(len(d_), len(ts)); first = np.argmax(inside, 1); got = inside[np.arange(len(d_)), first]
            hit[c0:c0 + 2000] = np.where(got, ts[np.maximum(first - 1, 0)], -1.0)
        ok = hit > 0; lo = hit.copy(); hi = hit - (ts[0] - ts[1])           # refine: outside at lo, inside at hi
        for _ in range(10):
            mid = (lo + hi) / 2; Pm = (OC[None] + mid[:, None] * dr).astype(F); ins = self.mask(Pm) < 0
            hi = np.where(ins, mid, hi); lo = np.where(ins, lo, mid)
        P = (OC[None] + lo[:, None] * dr).astype(F)[ok]; lottery = lottery[ok]
        Nn = S.grad(self.mask, P, .004); Nn = Nn / np.maximum(np.linalg.norm(Nn, axis=1, keepdims=True), 1e-9)
        out = np.clip((Nn * S.grad(self.band_form, P, .01)).sum(1) * 2, 0, 1)
        sel = np.where(lottery < out + .02)[0][:n]
        P, Nn = P[sel], Nn[sel]
        return P, Nn, self.mask_paint(P, Nn)

    def _band_disp(self, P, N):
        """The domino mask's knit: V stitches in rows across it, a twisted look on its rolled edges, a little lumpy."""
        h, row, col = knit_cells(self.knit_uv(P))
        out = np.clip((N * S.grad(self.band_form, P, .01)).sum(1) * 2, 0, 1)
        rim = np.clip(1 - np.abs(self.band_region(P)) / .040, 0, 1)
        q = q_of(P); rib = .0070 * np.sin((q[:, 0] + q[:, 1]) * 110) ** 2
        d = .0085 * (h - .38) * (1 - rim) + rib * rim
        return ((d + .006 * S.fbm(P * 2.6, 2, 51) + .003 * S.fbm(P * 7, 2, 53)) * out).astype(F)

    def onq(self, q, f, off=0.0):
        """Where the ray from OC in the direction q first meets the surface f (from outside)."""
        az, el = q; dr = v3(np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el))
        t = np.linspace(1.7, .2, 600).astype(F); P = OC[None] + t[:, None] * dr[None]
        i = int(np.argmax(f(P) < F(off))); return P[max(i - 1, 0)]

    def _ties(self):
        """The ties: from each wing tip back over her hair, above her ears, to a knot at the back; and the two loose ends."""
        HC = v3(0, .06, .15); off = HAIR_T + CORD_R
        knot = snap(self.scalp, [(0, .74, .34)], off=off + .01)[0]
        self.knot = knot; self.ties = []; self.tie_ends = []
        tipq = {-1: (-.89, .385), 1: (.875, .385)}
        for s in (-1, 1):
            tip = self.onq(tipq[s], self.mask_solid, .0)
            a0 = float(np.arctan2(tip[0] - HC[0], -(tip[1] - HC[1]))); a1 = s * (np.pi - .16)
            az = np.linspace(a0, a1, 28)[2:]; f_ = np.linspace(0, 1, 28)[2:]
            zz = tip[2] + (knot[2] - tip[2]) * f_ + .03 * np.sin(np.pi * f_)
            pts = np.stack([np.sin(az) * .9, HC[1] - np.cos(az) * .9, zz], 1).astype(F)
            pts = snap(self.scalp, pts, off=off)
            self.ties.append(np.vstack([tip[None], pts, (knot + v3(s * .035, -.01, 0))[None]]).astype(F))
            dn = np.array([knot + v3(s * .040, .030, -.040), knot + v3(s * .090, .110, -.120), knot + v3(s * .130, .190, -.230), knot + v3(s * .165, .245, -.360),
                           knot + v3(s * .200, .285, -.480 + .05 * s)], F)                  # away from her head: they show against the light
            self.tie_ends.append(dn)

    def hair_w(self, P):
        """Above her hairline (> 0): round the face over her forehead, down at the temples, round her ears, low at the nape."""
        az = np.abs(np.arctan2(P[:, 0], -(P[:, 1] - .06)))
        zh = np.interp(az, [0, .55, .95, 1.12, 1.45, 1.80, 2.2, 2.6, np.pi], [.72, .69, .46, .34, .33, .10, -.32, -.52, -.58])
        return (P[:, 2] - zh).astype(F)

    def hair_cap(self, n=9000, k=16, seed=11):
        """Her silver hair, combed back from the hairline into the bun: strands (n, k, 3) lying on her scalp, layered."""
        rng = np.random.default_rng(seed); HC = v3(0, .06, .12)
        d = rng.normal(size=(n * 4, 3)).astype(F); d /= np.linalg.norm(d, axis=1, keepdims=True)
        ref = snap(S.ellip((0, .05, .20), (.715, .665, .615)), HC + d * .7, it=8)   # which strands grow is decided on a fixed skull, so the
        pick = np.where(self.hair_w(ref) > .005)[0][:n]                              # same ones grow whatever her face does (none pop at the hairline)
        roots = snap(self.scalp, (HC + d * .7)[pick], it=8); n = len(roots)
        top, bd = self.bun(); base = top - bd * HAIR_T
        tg = roots - base; tg = tg - (tg @ bd)[:, None] * bd; tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-6)
        ends = base + tg * (.18 + .03 * rng.random(n))[:, None]
        a = roots - HC; a /= np.linalg.norm(a, axis=1, keepdims=True); b = ends - HC; b /= np.linalg.norm(b, axis=1, keepdims=True)
        om = np.arccos(np.clip((a * b).sum(1), -1, 1))[:, None]; so = np.maximum(np.sin(om), 1e-4)
        tt = np.linspace(0, 1, k)
        lay = rng.random(n) ** 1.5
        P = []
        for t in tt:
            dr = (np.sin((1 - t) * om) * a + np.sin(t * om) * b) / so
            P.append(HC + dr * .8)
        P = np.stack(P, 1).reshape(-1, 3).astype(F)
        front = np.clip(-(roots[:, 1] + .15) / .35, 0, 1)            # swept back from the front with a little lift, so it shows from the front
        side = np.clip((np.abs(roots[:, 0]) - .38) / .22, 0, 1) * np.clip((roots[:, 2] + .1) / .3, 0, 1)    # soft waves at the temples
        wave = (1 + .85 * side[:, None] * np.sin(tt[None] * np.pi * 3.2 + roots[:, 2:3] * 9) * np.sin(np.pi * np.clip(tt[None] * 1.4, 0, 1))) * (1 + 1.0 * side[:, None])
        lift = (HAIR_T * (.25 + .75 * lay)[:, None] * (.55 + .45 * np.sin(np.pi * np.clip(tt[None] * 1.3, 0, 1))) * (1 + 1.1 * front[:, None]
                * np.sin(np.pi * np.clip(tt[None] * 1.6, 0, 1))) * wave).reshape(-1).astype(F)
        for _ in range(8):
            P = P - S.grad(self.scalp, P, .004) * (self.scalp(P) - lift)[:, None]
        P = P.reshape(n, k, 3)
        P[:, 0] = roots + (P[:, 0] - roots) * .0                       # the root stays put
        return P

    # ==================================================================== the glasses
    def _glasses(self):
        """Big round frames, a little crooked, resting on her nose and pushed out by her cheeks and the knit."""
        self.RL, self.RR = .200, .031                                 # lens radius, rim thickness
        R = S.euler(-8, 3.5, 0)                                       # tilted in at the bottom; crooked
        sep, x0 = .330, .004
        solid = getattr(self, 'solid_g', self.solid) if OPTS.get('seat', True) else self.solid   # seated: pressing into the knit, not floating off it
        ys = np.linspace(-1.3, -.45, 300).astype(F)

        def nose_y(z):                                                # the front of her nose (or of the mask on it) at this height
            P = np.stack([np.full_like(ys, x0), ys, np.full_like(ys, z)], 1); d = self.f(P) if self.kind == 'hood' else self.solid(P)
            i = int(np.argmax(d < 0)); return float(ys[i])
        z, y = .185, -.80
        for _ in range(30):                                           # lenses at her eyes; whatever they touch pushes them out
            rims = self._frame(v3(x0, y, z), R, sep)[0]
            P = np.concatenate(rims); need = F(self.RR + .008) - solid(P)
            i = int(np.argmax(need)); push = float(need[i])
            if push <= 1e-4:
                break
            g = S.grad(solid, P[i:i + 1], .006)[0]
            if g[2] > .5 * abs(g[1]): z += push * .70; y -= push * .50 + .002     # big cheeks lift them
            else: y -= push * .95 + .002
        g0 = v3(x0, y, z)
        zb = float(self._frame(g0, R, sep)[1][6][2])
        self.nose_mid = v3(x0, nose_y(zb) - .021 - .004, zb)            # the keyhole bridge dips back to sit on her nose
        self.g0, self.gR, self.gsep = g0, R, sep
        self.rims, self.bridge, self.temple_start = self._frame(g0, R, sep, self.nose_mid)
        # the arms: from the hinges back over the knit to her ears, resting on it
        self.temples = []
        for k, s in (('r', -1), ('l', 1)):
            h0 = self.temple_start[k]
            ear = v3(s * .735, .10, .17) if self.kind == 'hood' else v3(s * .705, .03, .215)
            pts = np.array([h0 + (ear - h0) * t for t in np.linspace(0, 1, 22)], np.float32)
            pts = np.vstack([pts, [ear + v3(-s * .015, .075, -.060), ear + v3(-s * .035, .105, -.120)]]).astype(np.float32)
            xs = np.linspace(1.25, 0, 500).astype(F)                   # seen from the side: lay it over whatever sticks out most
            for _ in range(3):
                for i in range(1, len(pts)):
                    Pq = np.stack([s * xs, np.full_like(xs, pts[i, 1]), np.full_like(xs, pts[i, 2])], 1)
                    hit = solid(Pq) < F(.016 + .010)
                    if hit.any():                                      # nothing there (in front of her face): leave it in the air
                        j = int(np.argmax(hit)); pts[i, 0] = s * max(abs(float(pts[i, 0])), float(xs[max(j - 1, 0)]))
                pts[1:-1, 0] = s * np.maximum(np.abs(pts[1:-1, 0]), np.abs(.5 * pts[1:-1, 0] + .25 * (pts[:-2, 0] + pts[2:, 0])))
            self.temples.append(pts)

    def _frame(self, g0, R, sep, nose=None):
        rims = []; tstart = {}
        th = np.linspace(0, 2 * np.pi, 72, endpoint=False)
        for k, s in (('r', -1), ('l', 1)):
            Rk = R @ S.euler(0, 0, -s * 6)                            # each lens turns a little towards its side
            c = g0 + R @ v3(s * sep, 0, 0)
            ex, ez = Rk @ v3(1, 0, 0), Rk @ v3(0, 0, 1)
            rims.append((c[None] + self.RL * (np.cos(th)[:, None] * ex + np.sin(th)[:, None] * ez)).astype(np.float32))
            a = np.radians(12)
            tstart[k] = (c + (self.RL + .012) * (s * np.cos(a) * ex + np.sin(a) * ez) + R @ v3(0, .03, 0)).astype(np.float32)
        a, b = rims[0], rims[1]
        ia = a[np.argmax(a[:, 0] + .4 * a[:, 2])]; ib = b[np.argmin(b[:, 0] - .4 * b[:, 2])]
        mid = (ia + ib) / 2 + R @ v3(0, .012, .055)
        if nose is not None:                                          # through the point where it rests on her nose
            mid = 2 * v3(mid[0], nose[1], mid[2]) - (ia + ib) / 2
        bridge = S.bez(ia, mid, ib, n=13).astype(np.float32)
        self.lens_frames = {}
        for k, s in (('r', -1), ('l', 1)):
            Rk = R @ S.euler(0, 0, -s * 6); c = g0 + R @ v3(s * sep, 0, 0)
            self.lens_frames[k] = (c.astype(np.float32), Rk.astype(np.float32))
        return rims, bridge, tstart

    # ==================================================================== the bun
    def bun(self):
        """Where the bun sits: its base centre (on the scalp, or on her combed hair), and its axis (gran.bun winds the hair)."""
        d = BUN_D
        top = snap(self.scalp, [BUN_C + d * .75])[0]
        return (top if self.kind == 'hood' else top + d * HAIR_T * .8), d

    # ==================================================================== where the wool goes
    def brow_path(self, k, n=12):
        e = self.E; s = -1 if k == 'r' else 1; b, t = e['brow_' + k], e['tilt_' + k]
        z = .440 + .125 * b
        p = [(s * .090, -.690, z - .020 - .13 * t), (s * .230, -.712, z + .040 - .02 * t), (s * .370, -.655, z + .040 + .05 * t), (s * .485, -.555, z - .030 + .09 * t)]
        return S.catmull(p, n)
    BROW_R = (.032, .048, .042, .018)

    # ==================================================================== paint
    def paint(self, P, N):
        srgb = S.srgb
        c = np.tile(np.array(srgb('#e4a787')), (len(P), 1))
        rosy = np.array(srgb('#e2796c')); pale = np.array(srgb('#f1cdb6')); lip = np.array(srgb('#d9487a')); lid = np.array(srgb('#bf8079'))      # coral rouge, pink lipstick: not the same

        def blob(p, r):
            d = P - v3(*p); return np.exp(-(d * d).sum(1) / (r * r))[:, None]
        n = S.fbm(P * 3.1, 3, 8)[:, None]; n2 = S.fbm(P * 9, 2, 21)[:, None]
        c = c * (1 + .08 * n) * (1 + .04 * n2)
        ck = self.E['cheek']
        for p, r, a in (((-.38, -.74, -.03 + .09 * ck), .26, 1.0), ((.38, -.74, -.02 + .09 * ck), .26, 1.0), ((.01, -1.04, -.01), .14, .60), ((0, -.75, -.74), .18, .25)):
            c = c + (rosy - c) * blob(p, r) * np.clip(a + .25 * n2 + .12 * n, 0, 1)
        for k in EYE:
            c = c + (lid - c) * blob(EYE[k] + v3(0, -.10, .13), .12) * .45                # mauve lids
            c = c + (np.array(srgb('#d39a8a')) - c) * blob(EYE[k] + v3(0, -.12, -.18), .12) * .30
        on = np.zeros(len(P), np.float32)                              # lipstick, neatly inside the lip line: she dresses up for her Friday
        for cp0, rr0 in self.lip_tubes:                                 # (the lip resampled finely along its length: solid, no pale bands between samples)
            L_ = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(cp0, axis=0), axis=1))]); u_ = np.linspace(0, L_[-1], 160)
            cp = np.stack([np.interp(u_, L_, cp0[:, k]) for k in range(3)], 1).astype(np.float32); rr_ = np.interp(u_, L_, rr0).astype(np.float32)
            D = np.linalg.norm(P[:, None, :].astype(np.float32) - cp[None], axis=2)
            on = np.maximum(on, np.clip((rr_[None] + .004 - D) / .007 + .5, 0, 1).max(1))
        c = c + (lip - c) * (on * .97)[:, None]
        if self.hole is not None:
            inside = np.clip(1.2 - np.abs(self.hole(P)) / .030, 0, 1) * np.clip((P[:, 1] - (self.mouth[4] + .03)) / .05, 0, 1)
            c = c + (np.array(srgb('#3a0e10')) - c) * inside[:, None]
        if self.kind == 'hood':
            tp = np.clip(1 - self.top(P) / .10, 0, 1)                # the scalp under the bun is hair-coloured
        else:
            tp = np.clip(self.hair_w(P) / .03 + .5, 0, 1)           # under her hair
            for s in (-1, 1):
                c = c + (rosy - c) * blob((s * .73, .06, .04), .16) * .35          # pink ears
        c = c + (np.array(srgb('#b9b4ac')) - c) * tp[:, None]
        return np.clip(c, 0, 1)


STRIPE = (-18, -15)                  # which rows of the hood are lilac: one stripe, round her neck
