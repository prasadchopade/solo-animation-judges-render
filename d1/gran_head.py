# Direction 1, the Friday robber: the grandmother's head. Small and round, apple cheeks, a button nose, a strong little chin,
# laugh lines and crow's feet (she has laughed all her life). Over it, the balaclava she knitted herself: a face opening so
# wide it hides nothing (two eye holes and a mouth hole that ran into each other), a hole in the top for her bun, one lilac
# stripe. Big round glasses sit on her nose, outside the mask.
# Head units like Frank's: about 2 tall, centre at the cheekbones, facing -Y. Every expression is a fresh sculpt, and the
# knit is sculpted round each one, so it stretches with her face. Pure numpy: it previews outside Blender.
import numpy as np
from jl import sdf as S, garment as G
from jl.sdf import F, v3, norm

# l = her left = +X (picture right); r = -X
NEUTRAL = dict(
    lid_r=.70, lid_l=.68,          # upper lid: 0 shut .. 1 wide open
    low_r=.32, low_l=.30,          # lower lid push (a smile pushes it up)
    brow_r=.20, brow_l=.24,        # brow height
    tilt_r=-.08, tilt_l=-.08,      # brow slant: + inner end down (cross), - inner end up (hopeful, touched)
    open=.0, wide=.0, smile=.50, skew=.05, cheek=.45,
    press=.0,                      # lips pressed together and rolled in
    purse=.0,                      # lips pushed forward and gathered
    puff=.0,                       # cheeks full of a held-in laugh
    chin=.0,                       # the chin pushed up: holding something in
    nose=.0,                       # the nose wrinkled up: a sniff
    squeeze=0, gaze=(0.0, 0.0), teeth=0, tongue=0, glint=0)

EXPR = dict(
    # the bank: planning it, doing it, the giggle she can't hold, the laugh
    robber=dict(lid_r=.62, lid_l=.56, low_r=.62, low_l=.66, brow_r=.78, brow_l=.12, tilt_r=-.25, tilt_l=.45, smile=1.08, wide=.58, open=.16, teeth=1,
                cheek=1.0, skew=.50, gaze=(.0, .04)),
    mischief=dict(lid_r=.52, lid_l=.46, low_r=.55, low_l=.60, brow_r=.06, brow_l=.62, tilt_r=.50, tilt_l=-.12, purse=.55, smile=.62, skew=.70, wide=-.30,
                  cheek=.62, gaze=(.60, .02)),
    giggle=dict(squeeze=1, lid_r=.0, lid_l=.0, low_r=1.15, low_l=1.15, brow_r=.62, brow_l=.66, tilt_r=-.50, tilt_l=-.48, press=1.0, smile=.95, wide=.30,
                cheek=1.20, puff=.55, chin=.35, skew=.10),
    laugh=dict(squeeze=1, lid_r=.0, lid_l=.0, low_r=1.15, low_l=1.15, brow_r=.70, brow_l=.74, tilt_r=-.08, tilt_l=-.06, open=.85, wide=.80, smile=1.25,
               cheek=1.25, teeth=1, tongue=1, skew=-.04),
    # with the officer
    caught=dict(lid_r=.80, lid_l=.82, low_r=.40, low_l=.38, brow_r=.66, brow_l=.72, tilt_r=-.80, tilt_l=-.75, smile=.85, wide=.70, press=.55, skew=-.30,
                cheek=.78, gaze=(-.32, .10)),
    tease=dict(lid_r=.84, lid_l=.60, low_r=.45, low_l=.66, brow_r=.30, brow_l=.98, tilt_r=.28, tilt_l=-.32, smile=1.0, wide=.38, skew=.80, open=.10, teeth=.8,
               cheek=.92, gaze=(.30, .0)),
    sniff=dict(lid_r=.30, lid_l=.28, low_r=.26, low_l=.26, brow_r=.80, brow_l=.90, tilt_r=.0, tilt_l=.0, smile=.08, press=.55, nose=.85, cheek=.35,
               gaze=(.0, -.20), chin=.25, skew=.15),
    # the Fridays
    wait=dict(lid_r=.82, lid_l=.82, low_r=.30, low_l=.30, brow_r=.52, brow_l=.56, tilt_r=-.36, tilt_l=-.34, smile=.48, cheek=.48, gaze=(.48, .12)),
    empty=dict(lid_r=.52, lid_l=.52, low_r=.32, low_l=.32, brow_r=.06, brow_l=.06, tilt_r=.10, tilt_l=.10, smile=-.04, press=.75, cheek=.16, chin=.12,
               gaze=(-.04, -.44)),
    curtsy=dict(lid_r=.40, lid_l=.40, low_r=.48, low_l=.48, brow_r=.48, brow_l=.48, tilt_r=-.15, tilt_l=-.15, smile=.62, wide=.05, cheek=.62, gaze=(.0, -.30)),
    # at her door
    oh=dict(lid_r=1.05, lid_l=1.06, low_r=.0, low_l=.0, brow_r=1.0, brow_l=1.0, tilt_r=-.10, tilt_l=-.08, open=.42, wide=-.85, purse=.55, smile=.0, cheek=.10),
    moved=dict(lid_r=.62, lid_l=.60, low_r=.56, low_l=.56, brow_r=.48, brow_l=.52, tilt_r=-.55, tilt_l=-.50, press=.70, chin=.90, smile=.25, nose=.40,
               cheek=.50, glint=1),
)

# how she holds her head for each face: degrees about X (minus = chin up), Y (roll), Z (turn to her left)
POSE = dict(neutral=(-5, 2, 3), robber=(-12, 4, 6), mischief=(3, -6, -12), giggle=(6, 10, -4), laugh=(-20, -5, 4), caught=(9, 10, 4),
            tease=(-4, -9, 10), sniff=(-17, 6, -14), wait=(-4, 3, 22), empty=(8, 0, -6), curtsy=(10, -12, 3), oh=(-6, 0, -2), moved=(-11, 4, 6))


def expr(name, **kw):
    e = dict(NEUTRAL); e.update(EXPR.get(name, {}) if isinstance(name, str) else name); e.update(kw)
    return e


EYE_R = .152
EYE = {'r': v3(-.258, -.574, .180), 'l': v3(.253, -.570, .188)}         # small, bright, not quite level

GAP, MT = .006, .044                 # the knit sits a whisker off the skin; how thick it is
ROLL_R, ROLL_H = .036, .030          # the rolled edge round the holes: its radius, and its centre's height above the skin
OC = v3(0, .32, -.02)                # the face opening is drawn in angles seen from here
QG, QN = 1.3, 521                   # the grid the opening's distance is kept on
KC = v3(0, .05, .18)                 # the knit's rows and columns are counted from here
GAUGE = 2 * np.pi * .72 / 68         # 68 stitches round her head
BUN_D = norm((0, .58, 1))            # where the bun comes out
BUN_C = v3(0, .06, .25)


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
    def __init__(self, E):
        self.E = e = E
        ck, sm, oc = e['cheek'], e['smile'], e['open']
        smp = max(sm, 0)
        # ---------------------------------------------------------------- the masses (the knit follows these)
        u = S.union(S.ellip((0, .05, .25), (.665, .665, .630)), S.ellip((0, -.04, -.25), (.700 + .02 * smp, .655, .56)), k=.45)
        u = S.union(u, S.ellip((0, -.16, -.50 - .15 * oc), (.50, .52, .30)), k=.22)                       # the jaw drops when she opens
        for s, o in ((-1, .0), (1, .012)):
            pf = e['puff']
            u = S.union(u, S.ellip((s * (.345 + .02 * ck + .03 * pf), -.578 - .045 * ck - .02 * pf, -.14 + .10 * ck + o - .03 * pf),
                                   (.215 + .02 * ck + .05 * pf, .195 + .02 * pf, .190 + .02 * ck + .03 * pf)), k=.17)          # apple cheeks
            u = S.union(u, S.ellip((s * .46, -.34, -.48 - .05 * oc), (.255 + .04 * pf, .30, .25)), k=.20)                # soft jowls
        ch = e['chin']
        u = S.union(u, S.ellip((0, -.585 - .03 * ch, -.705 - .22 * oc + .035 * ch), (.185, .165, .150)), k=.13)       # a strong little chin
        u = S.union(u, S.ellip((0, -.30, -.82 - .12 * oc), (.42, .36, .22)), k=.16)
        for s, b in ((-1, e['brow_r']), (1, e['brow_l'])):
            z0 = .385 + .09 * b
            u = S.union(u, S.tube([(s * .10, -.625, z0 - .02), (s * .27, -.640, z0 + .025), (s * .46, -.52, z0 - .03)], [.06, .068, .05]), k=.12)
        for s in (-1, 1):
            u = S.union(u, S.ellip((s * .655, .10, .05), (.10, .17, .24), S.euler(0, s * 10, s * 18)), k=.10)        # ears, only bumps
        u = S.union(u, S.cone((0, .12, -.55), (0, .16, -1.32), .39, .37), k=.16)                                   # neck
        self.under = u
        base = u
        # ---------------------------------------------------------------- eyes: sockets, bags, the hooded fold
        for k, c in EYE.items():
            base = S.sub(base, S.ellip(c + v3(0, -.12, .0), (.168, .14, .152)), k=.12)
        for k, c in EYE.items():
            s = -1 if k == 'r' else 1
            base = S.union(base, S.tube([c + v3(-.13, -.045, -.150), c + v3(0, -.096, -.186), c + v3(.13, -.045, -.150)], [.020, .030, .020]), k=.07)
            hood = .30 * (1 - min(e['brow_' + k], 1)) + .25
            base = S.union(base, S.tube([c + v3(-s * .12, -.075, .140), c + v3(0, -.110, .172 - .01 * hood), c + v3(s * .15, -.055, .125 - .02 * hood)],
                                        [.014, .021, .016]), k=.05)
        # ---------------------------------------------------------------- the button nose
        nw = e['nose']
        tip = v3(.008, -.915 - .01 * nw, -.035 + .03 * nw)
        base = S.union(base, S.tube([(0, -.655, .175), (0, -.735, .095), (.004, -.83, .020), tip], [.042, .054, .084, .116], k=.03), k=.07)
        base = S.union(base, S.ellip(tip, (.120, .114, .110)), k=.05)
        for s in (-1, 1):
            base = S.union(base, S.ellip((s * (.112 + .02 * nw) + .006, -.805, -.090 + .028 * nw), (.082, .095, .072)), k=.05)
            base = S.sub(base, S.ellip((s * .062 + .006, -.874, -.146 + .022 * nw), (.036, .046, .032)), k=.03)
        if nw > .2:                                                    # bunny lines on the bridge
            for s in (-1, 1):
                ln = snap(base, [(s * .055, -.72, .13), (s * .085, -.74, .075)])
                base = S.sub(base, S.tube(ln, .007), k=.02 * min(1, nw * 1.3))
        # ---------------------------------------------------------------- round the mouth
        pr, pu = e['press'], e['purse']
        base = S.union(base, S.ellip((0, -.630 - .03 * pu, -.350 + .02 * sm), (.300 + .03 * e['wide'] - .06 * pu, .150, .160)), k=.12)
        # laugh lines: from the nose's wings round the corners of the mouth, deeper the more she smiles
        for s in (-1, 1):
            wd = .03 * e['wide'] + .02 * ck
            pts = snap(base, [(s * (.128 + .01 * ck), -.840, -.090), (s * (.218 + wd), -.800, -.200 + .02 * ck), (s * (.262 + wd), -.755, -.320 + .03 * smp),
                              (s * (.262 + wd), -.715, -.415 + .04 * smp - .10 * oc)])
            r = .007 + .008 * smp + .005 * ck
            base = S.sub(base, S.tube(pts, [r * .6, r, r * .8, r * .25]), k=.05)
        # crow's feet: three little fans at the outer corners, deeper with a smile
        cf = .45 + .55 * min(1, max(ck, e['low_r'], e['low_l'], 0))
        for k, c in EYE.items():
            s = -1 if k == 'r' else 1
            for j, dz in enumerate((.055, .0, -.058)):
                pts = snap(base, [c + v3(s * .168, .045, dz * .35), c + v3(s * .235, .105, dz * .9 + .004), c + v3(s * .300, .175, dz * 1.5 + .01)])
                base = S.sub(base, S.tube(pts, [.003, .0060 * cf, .002]), k=.018)
            # and the smile crease under the eye
            if ck > .5:
                pts = snap(base, [c + v3(-s * .06, -.090, -.205), c + v3(s * .05, -.095, -.215), c + v3(s * .16, -.040, -.175)])
                base = S.sub(base, S.tube(pts, [.003, .007 * (ck - .5), .003]), k=.025)
        # fine lines above the top lip (she has puckered it a lot)
        for j, x in enumerate((-.10, -.045, .045, .10)):
            pts = snap(base, [(x, -.79, -.255), (x * 1.05, -.80, -.315)])
            base = S.sub(base, S.tube(pts, [.0015, .0025 + .004 * pu]), k=.012)
        # ---------------------------------------------------------------- the mouth
        wd = e['wide']; sk = e['skew'] * .06
        w = .172 + .085 * wd + .03 * smp - .07 * pu - .02 * pr
        mz = -.402 - .03 * oc
        my = -.790 - .035 * pu
        cl = v3(w + sk, my + .078 + .03 * abs(wd) + .02 * pu, mz + .068 * sm + .035 * e['skew'])
        cr = v3(-w + sk, my + .078 + .03 * abs(wd) + .02 * pu, mz + .068 * sm - .035 * e['skew'])
        lowz = mz - .020 - .270 * oc - .020 * smp - .03 * pu * oc
        low = v3(sk, my - .006 + .03 * oc, lowz)
        upz = mz + .010 + .055 * oc * (1 - .5 * pu)
        up = v3(sk * .8, my - .010, upz)
        self.low_pts = S.bez(cr, low * 2 - (cr + cl) / 2, cl, n=14)
        self.up_pts = S.bez(cr, up * 2 - (cr + cl) / 2, cl, n=14)
        thin = 1 - .65 * pr
        tt = np.linspace(0, 1, 14)
        if oc > .03:
            poly = np.vstack([self.up_pts[:, [0, 2]] + [0, -.012], self.low_pts[::-1][:, [0, 2]] + [0, .010]]).astype(np.float64)
            yc = my + .16

            def hole(P, poly=poly, yc=yc):
                d = G.polydist(P[:, [0, 2]].astype(np.float64), poly).astype(F); ey = np.abs(P[:, 1] - F(yc)) - F(.19)
                return (np.minimum(np.maximum(d, ey), 0) + np.sqrt(np.maximum(d, 0) ** 2 + np.maximum(ey, 0) ** 2)).astype(F)
            base = S.sub(base, hole, k=.030); self.hole = hole
        else:
            seam = S.bez(cr, v3(sk, my - .04, mz - .005 - .02 * sm), cl, n=12)
            base = S.sub(base, S.tube(seam, .009 + .006 * pr), k=.035 + .015 * pr); self.hole = None
        lowlip = S.tube(self.low_pts + v3(0, 0, -.022), [(.016 + .016 * np.sin(np.pi * t)) * thin + .03 * pu * np.sin(np.pi * t) for t in tt])
        uplip = S.tube(self.up_pts + v3(0, -.004, .016), [(.011 + .013 * np.sin(np.pi * t) - .004 * np.sin(np.pi * t) ** 8) * thin + .026 * pu * np.sin(np.pi * t) for t in tt])
        base = S.union(base, lowlip, k=.030)
        base = S.union(base, uplip, k=.026)
        # the dip between the lower lip and the chin
        dz_ = lowz - .095 - .02 * ch
        base = S.sub(base, S.tube(snap(base, [(-.14, -.745, dz_ + .01), (0, -.770, dz_), (.14, -.745, dz_ + .01)]), [.012, .020 - .008 * ch, .012]), k=.05)
        if ch > 0:                                                    # a chin that's holding something in
            base = S.disp(base, lambda P: -.014 * ch * S.fbm(P * 11, 2, 4) * np.exp(-((P - v3(.0, -.70, -.70 - .22 * oc)) ** 2).sum(1) / .022))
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
        self._mask()
        self._glasses()

    # ==================================================================== the balaclava
    def _mask(self):
        e = self.E; oc = e['open']; ck = e['cheek']; wd = e['wide']
        br, bl_ = e['brow_r'], e['brow_l']
        # the face opening, as angles from OC: two big eye holes and a mouth hole that ran into each other
        def side(b, big):                                             # one side, top centre to bottom centre; x >= 0
            return [(0.00, .525 + .05 * (br + bl_)), (.12, .585 + .10 * b), (.27, .630 + .11 * b), (.44, .605 + .09 * b), (.60 + big, .51 + .05 * b),
                    (.74 + big, .36), (.835 + big, .18), (.860 + big, .00), (.805 + big * .5, -.100 + .02 * ck), (.800, -.220),
                    (.760 + .02 * wd, -.360 - .05 * oc), (.620 + .02 * wd, -.500 - .14 * oc), (.42, -.575 - .21 * oc), (.20, -.600 - .25 * oc),
                    (0.00, -.605 - .26 * oc)]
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
            return ((a - .275) * L).astype(F)
        self.cut, self.top = cut, hole
        holes = lambda P: np.minimum(cut(P), hole(P))
        u = self.under

        def knit(P, hollow=True):
            uu = u(P); ho = holes(P)
            solid = S.smax(uu - F(GAP + MT), -ho, .006)
            body = np.maximum(solid, -(uu - F(GAP))) if hollow else solid          # the knit is MT thick
            roll = np.sqrt(ho ** 2 + (uu - F(GAP + ROLL_H)) ** 2) - F(ROLL_R)       # a round rolled edge along each hole, lying on the skin
            return S.smin(body, roll, .014)
        self.mask = knit
        self.mask_solid = lambda P: knit(P, False)                    # for things that rest on it
        self.solid = lambda P: np.minimum(self.f(P), knit(P, False))
        self.holes = holes

    def knit_disp(self, P, N):
        """V stitches on the outside of the knit, ribs on the rolled edges, and the lumps of a home-made thing."""
        h, row, col = knit_cells(knit_uv(P))
        out = np.clip((N * S.grad(self.under, P, .01)).sum(1) * 2, 0, 1)              # outside only, so it never touches her skin
        d = .0105 * (h - .38)
        tc, ct = self.top(P), self.cut(P)
        rim = np.clip(1 - np.minimum(np.abs(tc), np.abs(ct)) / .048, 0, 1)
        q = q_of(P); ph = np.arctan2(q[:, 1] - .0, q[:, 0])
        d2 = P - BUN_C; e2 = np.cross(BUN_D, (1, 0, 0)); tp = np.arctan2(d2 @ e2, d2[:, 0])
        rib = .0085 * np.sin(np.where(np.abs(tc) < np.abs(ct), tp * 40, ph * 104)) ** 2
        d = d * (1 - rim) + rib * rim
        return ((d + .010 * S.fbm(P * 2.6, 2, 51) + .004 * S.fbm(P * 7, 2, 53)) * out).astype(F)

    def mask_paint(self, P, N):
        h, row, col = knit_cells(knit_uv(P))
        rasp = np.array(S.srgb('#c8336a')); lilac = np.array(S.srgb('#b4a0db'))
        c = np.tile(rasp, (len(P), 1))
        stripe = (row >= STRIPE[0]) & (row < STRIPE[1])
        c[stripe] = lilac
        rng = np.random.default_rng(3); jit = rng.normal(size=4096) * .045
        c = c * (1 + jit[(row * 131 + col * 31) % 4096][:, None])                            # one stitch a shade off the next
        c = c * (.80 + .22 * h[:, None])                                                         # deep between the stitches
        c = c * (1 + .06 * S.fbm(P * 3, 2, 57)[:, None])
        return np.clip(c, 0, 1)

    # ==================================================================== the glasses
    def _glasses(self):
        """Big round frames, a little crooked, resting on her nose and pushed out by her cheeks and the knit."""
        e = self.E
        self.RL, self.RR = .182, .030                                 # lens radius, rim thickness
        R = S.euler(-8, 3.5, 0)                                       # tilted in at the bottom; crooked
        sep, x0 = .306, .004
        solid = self.solid
        ys = np.linspace(-1.3, -.45, 300).astype(F)

        def nose_y(z):                                                # the front of her nose at this height
            P = np.stack([np.full_like(ys, x0), ys, np.full_like(ys, z)], 1); d = self.f(P)
            i = int(np.argmax(d < 0)); return float(ys[i])
        z, y = .175, -.80
        for _ in range(30):                                           # lenses at her eyes; whatever they touch pushes them out
            rims = self._frame(v3(x0, y, z), R, sep)[0]
            P = np.concatenate(rims); need = F(self.RR + .008) - solid(P)
            i = int(np.argmax(need)); push = float(need[i])
            if push <= 1e-4:
                break
            g = S.grad(solid, P[i:i + 1], .006)[0]
            y -= push * .95 + .002
            if g[2] > .5 * abs(g[1]): z += push * .30                  # big cheeks lift them a little
        g0 = v3(x0, y, z)
        zb = float(self._frame(g0, R, sep)[1][6][2])
        self.nose_mid = v3(x0, nose_y(zb) - .021 - .004, zb)            # the keyhole bridge dips back to sit on her nose
        self.g0, self.gR, self.gsep = g0, R, sep
        self.rims, self.bridge, self.temple_start = self._frame(g0, R, sep, self.nose_mid)
        # the arms: from the hinges back over the knit to her ears, resting on it
        self.temples = []
        for k, s in (('r', -1), ('l', 1)):
            h0 = self.temple_start[k]
            ear = v3(s * .735, .10, .17)
            pts = np.array([h0 + (ear - h0) * t for t in np.linspace(0, 1, 22)], np.float32)
            pts = np.vstack([pts, [ear + v3(-s * .02, .085, -.075), ear + v3(-s * .05, .12, -.17)]]).astype(np.float32)
            xs = np.linspace(1.25, 0, 500).astype(F)                   # seen from the side: lay it over whatever sticks out most
            for _ in range(3):
                for i in range(1, len(pts)):
                    Pq = np.stack([s * xs, np.full_like(xs, pts[i, 1]), np.full_like(xs, pts[i, 2])], 1)
                    j = int(np.argmax(solid(Pq) < F(.016 + .010)))
                    pts[i, 0] = s * max(abs(float(pts[i, 0])), float(xs[max(j - 1, 0)]))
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
        """Where the bun sits: its base centre on the scalp, its axis, its radius."""
        d = BUN_D
        top = snap(self.under, [BUN_C + d * .75])[0]
        return top, d

    # ==================================================================== where the wool goes
    def brow_path(self, k, n=12):
        e = self.E; s = -1 if k == 'r' else 1; b, t = e['brow_' + k], e['tilt_' + k]
        z = .408 + .125 * b
        p = [(s * .085, -.690, z - .020 - .13 * t), (s * .215, -.712, z + .040 - .02 * t), (s * .345, -.660, z + .040 + .05 * t), (s * .450, -.570, z - .030 + .09 * t)]
        return S.catmull(p, n)
    BROW_R = (.030, .044, .038, .016)

    # ==================================================================== paint
    def paint(self, P, N):
        srgb = S.srgb
        c = np.tile(np.array(srgb('#ecb79c')), (len(P), 1))
        rosy = np.array(srgb('#dc7a6c')); pale = np.array(srgb('#f3d2bd')); lip = np.array(srgb('#bd6670')); lid = np.array(srgb('#c99388'))

        def blob(p, r):
            d = P - v3(*p); return np.exp(-(d * d).sum(1) / (r * r))[:, None]
        n = S.fbm(P * 3.1, 3, 8)[:, None]; n2 = S.fbm(P * 9, 2, 21)[:, None]
        c = c * (1 + .08 * n) * (1 + .04 * n2)
        ck = self.E['cheek']
        for p, r, a in (((-.37, -.70, -.06 + .08 * ck), .23, .78), ((.37, -.70, -.05 + .08 * ck), .23, .80), ((.01, -.95, -.04), .13, .55), ((0, -.72, -.74), .18, .25)):
            c = c + (rosy - c) * blob(p, r) * np.clip(a + .25 * n2 + .12 * n, 0, 1)
        for k in EYE:
            c = c + (lid - c) * blob(EYE[k] + v3(0, -.10, .13), .12) * .45                # mauve lids
            c = c + (np.array(srgb('#d39a8a')) - c) * blob(EYE[k] + v3(0, -.12, -.18), .12) * .30
        lz = np.min(np.stack([np.linalg.norm(P - (q + np.array([0, 0, -.022])), axis=1) for q in self.low_pts]), 0)
        uz = np.min(np.stack([np.linalg.norm(P - (q + np.array([0, -.004, .016])), axis=1) for q in self.up_pts]), 0)
        c = c + (lip - c) * (np.clip(1.25 - np.minimum(lz, uz * 1.15) / .045, 0, 1) * .80)[:, None]
        if self.hole is not None:
            inside = np.clip(1.2 - np.abs(self.hole(P)) / .030, 0, 1) * np.clip((P[:, 1] - (self.mouth[4] + .03)) / .05, 0, 1)
            c = c + (np.array(srgb('#3a0e10')) - c) * inside[:, None]
        tp = np.clip(1 - self.top(P) / .10, 0, 1)                    # the scalp under the bun is hair-coloured
        c = c + (np.array(srgb('#b9b4ac')) - c) * tp[:, None]
        return np.clip(c, 0, 1)


STRIPE = (11, 14)                    # which rows are lilac: one stripe, round her head above the face
