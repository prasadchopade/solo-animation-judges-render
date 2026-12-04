# Direction 1, the Friday robber: the young officer's head. A long kind face, big ears that stick out, freckles, soft brown hair.
# Head units like Frank's: centre at the cheekbones, facing -Y, about 2.2 tall from crown to chin. Every expression is a fresh sculpt.
# Cut round the same head: his peaked cap (plain: no badge, crest, band pattern or number) and the balaclava he knitted himself,
# badly: crooked on his head, one eye hole bigger and higher than the other, a mouth hole off to one side, and two holes for his
# ears, which stick out through them. Pure numpy, so it previews outside Blender.
# Off duty he wears the bandit mask (a knitted domino mask tied at the back with yarn: the director's call, 4 Dec, to rhyme with
# hers); Head(mask='balaclava') still makes the balaclava.
import numpy as np
from jl import sdf as S, garment as G
from jl.sdf import F, v3, norm

# l = his left = +X (picture right); r = -X
NEUTRAL = dict(
    lid_r=.76, lid_l=.75,          # upper lid: 0 shut .. 1 wide open
    low_r=.30, low_l=.29,          # lower lid push (a smile pushes it up)
    brow_r=.30, brow_l=.34,        # brow height
    tilt_r=-.30, tilt_l=-.26,      # brow slant: - inner end up (kind, a little anxious); + inner end down (cross)
    open=.0, wide=.0, smile=.46, skew=.05, cheek=.36,
    press=.0,                      # lips pressed together (a smile held in)
    purse=.0,                      # lips pushed forward and gathered (an old lady's prim mouth)
    chin=.0,                       # the chin pulled in and up
    nose=.0, puff=.0, dimple=.0,
    gaze=(0.0, 0.0), teeth=0, tongue=0)

EXPR = dict(
    # on duty
    polite=dict(lid_r=.79, lid_l=.78, low_r=.32, low_l=.31, brow_r=.46, brow_l=.50, tilt_r=-.34, tilt_l=-.32, smile=.48, wide=.06, cheek=.42, skew=.06,
                gaze=(0.0, .02)),
    halflaugh=dict(lid_r=.82, lid_l=.82, low_r=.98, low_l=.98, brow_r=.74, brow_l=.74, tilt_r=-.30, tilt_l=-.30, smile=.92, wide=.24, press=1.0, skew=.0,
                   cheek=1.25, puff=.95, nose=.35, chin=.50, dimple=1.0, gaze=(.34, .32)),     # composing himself: lips rolled in, both corners up, eyes up and away
    stifle=dict(lid_r=.86, lid_l=.86, low_r=1.32, low_l=1.28, brow_r=.46, brow_l=.42, tilt_r=-.16, tilt_l=-.12, smile=.90, wide=.22, press=1.0, skew=.0,
                cheek=1.55, puff=.45, nose=.40, chin=.50, dimple=1.0, crow=1.0, gaze=(-.45, .30)),    # hiding a laugh: eyes squeezed into happy crescents (irises up in the slits)
    mug=dict(lid_r=.80, lid_l=.79, low_r=.22, low_l=.22, brow_r=.54, brow_l=.58, tilt_r=-.55, tilt_l=-.50, smile=.02, open=.05, wide=-.12, cheek=.14, skew=.0,
             gaze=(.04, -.46)),
    watch=dict(lid_r=.78, lid_l=.77, low_r=.26, low_l=.26, brow_r=.80, brow_l=.86, tilt_r=-.96, tilt_l=-.90, smile=-.10, press=.45, wide=-.12, cheek=.15,
               skew=.0, gaze=(-.42, -.12)),                                                    # worried: lips pressed, eyes off toward the steps
    # at her door, in the mask
    voice=dict(lid_r=.64, lid_l=.54, low_r=.50, low_l=.56, brow_r=1.12, brow_l=1.00, tilt_r=-.12, tilt_l=.0, purse=.85, smile=.25, wide=-.28, cheek=.65,
               chin=.70, skew=-.40, gaze=(.0, -.06)),
    iknow=dict(lid_r=.80, lid_l=.78, low_r=.54, low_l=.52, brow_r=.42, brow_l=.46, tilt_r=-.42, tilt_l=-.38, smile=.66, wide=.14, cheek=.66, skew=.08,
               gaze=(.0, -.26)),
    scold=dict(lid_r=.78, lid_l=.80, low_r=.38, low_l=.37, brow_r=.60, brow_l=.46, tilt_r=-.75, tilt_l=-.60, smile=.26, open=.07, wide=.04, cheek=.40,
               skew=-.22, teeth=0, gaze=(.0, -.20)),
)
EXPR['stifle_c'] = dict(EXPR['stifle'], gaze=(-.12, .30))                # the same, the irises nearly centred in the crescents (the head still turned away)
LABEL = dict(neutral='neutral', polite='polite (on duty)', watch='checking his watch', stifle='hiding a laugh behind his fist', halflaugh="the half-laugh he can't hold in", mug='finding the mug', voice="doing her voice",
             iknow='"I know."', scold='"You could\'ve just asked."')

# how he holds his head for each face: degrees about X (minus = chin up), Y (roll), Z (turn to his left)
POSE = dict(neutral=(-2, 1, 2), polite=(-3, -2, 3), watch=(7, 2, -7), halflaugh=(-6, 4, 8), stifle=(7, -5, -9), stifle_c=(7, -5, -9), mug=(11, 3, -5), voice=(-9, -13, 6), iknow=(10, 7, 3), scold=(6, -9, -5))


def expr(name, **kw):
    e = dict(NEUTRAL); e.update(EXPR.get(name, {}) if isinstance(name, str) else name); e.update(kw)
    return e


EYE_R = .166
EYE = {'r': v3(-.258, -.552, .262), 'l': v3(.254, -.548, .270)}         # kind, set a little wide, not quite level


def snap(f, pts, it=10, off=0.0):
    """Put points on a surface (or off above it)."""
    p = np.asarray(pts, np.float32).copy()
    for _ in range(it):
        p = p - S.grad(f, p, .004) * (f(p) - F(off))[:, None]
    return p


# ------------------------------------------------------------------------------------------------ freckles
def _freckle_seeds(n=150, seed=7):
    """Where the freckles are, as directions from inside the head: thick over the nose, scattered on the cheeks."""
    rng = np.random.default_rng(seed); out = []
    while len(out) < n:
        a = rng.normal(0, .36); b = rng.normal(-.05, .13) + .10 * abs(a)            # across (radians), up
        if abs(a) > .78 or b < -.30 or b > .16: continue
        if abs(a) < .09 and b > .05: continue                                    # not up the bridge between the eyes
        out.append((a, b, rng.uniform(.010, .024), rng.uniform(.30, .78)))
    return np.array(out, np.float32)


FRECKLES = _freckle_seeds()
FC = v3(0, .10, .06)


# ------------------------------------------------------------------------------------------------ the knit (mask): his own, bad
KC = v3(0, .06, .20)
GAUGE = 2 * np.pi * .74 / 52        # 52 stitches round his head: thick yarn, big needles
TWIST = 7.0                         # the mask sits crooked on his head (degrees)
STRIPE = (12, 15)                   # the balaclava's cream stripe (it wanders: he never kept a row straight)
BGAUGE = .052                       # the bandit mask: chunky yarn, about 38 stitches from ear to ear
BANDIT_TILT = -6.5                  # it sits crooked (degrees, his left side higher)
BANDIT_OFF = np.array([.022, .012]) # and a bit off to his left
LADDER = (-.012, .046, .150, .470)  # the run: across, width, from the bottom edge up to (mask space): down the bridge, over his nose
MASK_COL = '#4a6fd0'                # cornflower blue: friendly, a cousin of his uniform's navy, nothing like her raspberry
TIE2_COL = '#efe2c0'                # the second tie: cream, because the blue ran out


def knit_uv(P, g=GAUGE):
    """Knitted in the round: u = round the head, v = up. His rows wander a lot and his tension comes and goes."""
    d = P - KC
    u = .74 * np.arctan2(d[:, 0], -d[:, 1]); v = .72 * np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1]))
    u = u + .020 * S.fbm(P * 2.1, 2, 61)
    v = v + .030 * np.sin(u * 1.7 + .5) + .022 * S.fbm(P * 1.5, 2, 63) + .016 * np.sin(u * 4.1 + 1.2)
    v = v * (1 + .10 * S.fbm(P * .9, 2, 65))                                       # tight rows, loose rows
    return np.stack([u, v], 1)


def knit_cells(uv, g=GAUGE):
    """For each point: the V stitch's height (0..1), its row and its column."""
    u, v = uv[:, 0] / g, uv[:, 1] / (g * .74)
    c = u - np.floor(u) - .5; row = v + np.abs(c) * 1.15; r = row - np.floor(row) - .5
    leg = np.clip(1 - (np.abs(np.abs(c) - .25) / .25) ** 2, 0, 1) * np.clip(1 - (np.abs(r) / .52) ** 2.2, 0, 1)
    return leg ** .7, np.floor(row).astype(int), np.floor(u).astype(int)


class Head:
    def __init__(self, E, capped=False, mask=None, cap_tip=0.0):
        self.E = e = E; self.capped = capped; self.mask_kind = mask
        if cap_tip: self.CF = self.CF + v3(0, .02, cap_tip)                # the cap pushed back on his head (a worried man does this)
        ck, sm, oc = e['cheek'], e['smile'], e['open']
        smp = max(sm, 0); pf = e['puff']; ch = e['chin']
        # ---------------------------------------------------------------- the masses: tall skull, long face (the cap and knit fit these)
        sk = S.union(S.ellip((0, .07, .50), (.552, .610, .630)), S.ellip((0, -.30, .52), (.470, .300, .440)), k=.32)
        self.skull = sk
        u = S.union(sk, S.ellip((0, -.06, -.20), (.486, .576, .620)), k=.42)
        for s, o in ((-1, .0), (1, .010)):
            u = S.union(u, S.ellip((s * (.330 + .02 * ck + .02 * pf), -.468 - .045 * ck - .02 * pf, -.060 + .085 * ck + o), (.200 + .02 * ck + .04 * pf, .190 + .02 * pf, .200 + .02 * ck)), k=.18)
            u = S.union(u, S.ellip((s * .322, -.185, -.482 - .06 * oc), (.168, .300, .232)), k=.20)                      # the corners of his jaw: a young man's, not a boy's
            u = S.union(u, S.ellip((s * .320, -.420 - .02 * ck, -.260 + .04 * ck), (.170, .200, .190)), k=.20)            # young: no hollow under the cheekbone
        u = S.union(u, S.ellip((0, -.464 - .025 * ch, -.715 - .20 * oc + .035 * ch), (.178, .150, .142)), k=.15)           # a kind chin, a little squarer
        u = S.union(u, S.ellip((0, -.20, -.735 - .10 * oc), (.34, .32, .18)), k=.18)
        for s, b in ((-1, e['brow_r']), (1, e['brow_l'])):
            z0 = .445 + .085 * b
            u = S.union(u, S.tube([(s * .10, -.622, z0 - .02), (s * .27, -.630, z0 + .02), (s * .46, -.51, z0 - .03)], [.040, .046, .034]), k=.12)
        u = S.union(u, S.cone((0, .10, -.58), (0, .14, -1.95), .280, .322), k=.18)                                       # the neck
        u = S.union(u, S.ellip((0, -.212, -1.13), (.040, .036, .055)), k=.06)                                            # his Adam's apple
        self.under = u
        base = u
        # ---------------------------------------------------------------- the ears: big, and they stick out
        self.ear_root = {}
        ears = []
        for s, k, tw, zz in ((-1, 'r', 0.0, .150), (1, 'l', 6.0, .168)):
            R = (S.rot((1, 0, 0), -9) @ S.rot((0, 1, 0), s * 4) @ S.rot((0, 0, 1), -s * (49 + tw))).astype(F)
            root = v3(s * .515, .030, zz); c = root + R @ v3(0, .262, 0)
            self.ear_root[k] = (root, c, R)
            L = lambda x, y, z, s=s: (s * x, y, z)
            ear = S.ellip((0, 0, 0), (.068, .262, .365))
            ear = S.union(ear, S.ellip(L(.004, -.035, -.290), (.058, .128, .120)), k=.10)                                     # the lobe
            ear = S.sub(ear, S.ellip(L(.078, -.035, -.020), (.066, .152, .225)), k=.055)                                     # the bowl
            ear = S.sub(ear, S.ellip(L(.060, -.105, -.085), (.048, .072, .082)), k=.03)                                      # deeper by the hole
            rim = [L(.040, .240 * np.sin(a) * .93, .350 * np.cos(a) * .94) for a in np.radians(np.linspace(-38, 168, 16))]
            ear = S.union(ear, S.tube(rim, [.034] * 12 + [.030, .026, .022, .018]), k=.040)                                  # the rim (helix)
            ear = S.union(ear, S.tube([L(.050, .085, -.135), L(.058, .070, .030), L(.052, .010, .165)], [.020, .024, .016]), k=.035)   # antihelix
            ear = S.union(ear, S.tube([L(.054, .040, .110), L(.048, -.060, .205)], [.016, .012]), k=.03)
            ear = S.union(ear, S.ellip(L(.058, -.182, -.085), (.030, .036, .046)), k=.03)                                    # tragus
            ear = S.union(ear, S.ellip(L(-.035, -.215, .00), (.060, .085, .220)), k=.06)                                     # where it meets the head
            ears.append(S.move(ear, c, R))
        self.ears = S.union(*ears)
        base = S.union(base, self.ears, k=.06)
        # ---------------------------------------------------------------- eyes: sockets, a little softness under them
        for k, c in EYE.items():
            base = S.sub(base, S.ellip(c + v3(0, -.12, .0), (.182, .140, .160)), k=.10)
        for k, c in EYE.items():
            base = S.union(base, S.tube([c + v3(-.14, -.050, -.175), c + v3(0, -.098, -.210), c + v3(.14, -.050, -.175)], [.012, .016, .012]), k=.07)
        cw = e.get('crow', 0.0)
        if cw > 0:                                                     # a real smile in the eyes: crow's feet, and the bulge it pushes up under them
            for k, c in EYE.items():
                s = -1 if k == 'r' else 1
                for j, dz in enumerate((.080, .012, -.058)):
                    pts = snap(base, [c + v3(s * .190, .040, dz * .30), c + v3(s * .262, .112, dz * .95 + .004), c + v3(s * .332, .188, dz * 1.50 + .008)])
                    base = S.sub(base, S.tube(pts, [.003, .0070 * cw, .002]), k=.016)
                base = S.union(base, S.tube([c + v3(-.13, -.070, -.150), c + v3(0, -.122, -.172), c + v3(.13, -.070, -.150)], [.016 * cw, .028 * cw, .016 * cw]), k=.06)
        # ---------------------------------------------------------------- the nose: long, straight, a soft round end turned up a little
        nw = e['nose']
        tip = v3(.006, -.950 - .01 * nw, -.120 + .03 * nw)
        base = S.union(base, S.tube([(0, -.610, .300), (0, -.690, .160), (.003, -.808, .010), tip], [.060, .068, .084, .096], k=.03), k=.08)
        base = S.union(base, S.ellip(tip + v3(0, .008, .004), (.098, .092, .092)), k=.06)
        for s in (-1, 1):
            base = S.union(base, S.ellip((s * (.096 + .015 * nw) + .006, -.842, -.216 + .025 * nw), (.064, .072, .056)), k=.07)
            base = S.sub(base, S.ellip((s * .056 + .006, -.912, -.268 + .02 * nw), (.030, .040, .026)), k=.03)
        if nw > .2:
            for s in (-1, 1):
                base = S.sub(base, S.tube(snap(base, [(s * .050, -.735, .12), (s * .080, -.76, .06)]), .007), k=.02 * min(1, nw * 1.3))
        # ---------------------------------------------------------------- round the mouth
        pr, pu = e['press'], e['purse']; wd = e['wide']
        base = S.union(base, S.ellip((0, -.622 - .045 * pu, -.378 + .02 * sm), (.268 + .03 * wd - .08 * pu, .104, .112)), k=.12)
        for s in (-1, 1):                                              # the lines from his nose to the corners of his mouth: only when he smiles
            ww = .03 * wd + .02 * ck
            pts = snap(base, [(s * (.140 + .01 * ck), -.835, -.180), (s * (.234 + ww), -.790, -.272 + .02 * ck), (s * (.280 + ww), -.745, -.362 + .03 * smp),
                              (s * (.284 + ww), -.700, -.440 + .04 * smp - .10 * oc)])
            r = .002 + .007 * smp + .004 * max(ck - .3, 0)
            base = S.sub(base, S.tube(pts, [r * .5, r, r * .8, r * .2]), k=.045)
        sk_ = e['skew'] * .07
        w = .218 + .095 * wd + .040 * smp - .090 * pu - .022 * pr
        mz = -.448 - .03 * oc
        my = -.716 - .040 * pu
        cl = v3(w + sk_, my + .090 + .03 * abs(wd) + .02 * pu, mz + .085 * sm + .040 * e['skew'])
        cr = v3(-w + sk_, my + .090 + .03 * abs(wd) + .02 * pu, mz + .085 * sm - .040 * e['skew'])
        lowz = mz - .020 - .300 * oc - .015 * smp - .03 * pu * oc
        low = v3(sk_, my - .006 + .03 * oc, lowz)
        upz = mz + .008 + .060 * oc * (1 - .5 * pu)
        up = v3(sk_ * .8, my - .014, upz)
        self.low_pts = S.bez(cr, low * 2 - (cr + cl) / 2, cl, n=14)
        self.up_pts = S.bez(cr, up * 2 - (cr + cl) / 2, cl, n=14)
        thin = 1 - .60 * pr
        tt = np.linspace(0, 1, 14)
        if oc > .03:
            poly = np.vstack([self.up_pts[:, [0, 2]] + [0, -.012], self.low_pts[::-1][:, [0, 2]] + [0, .010]]).astype(np.float64)
            yc = my + .17

            def hole(P, poly=poly, yc=yc):
                d = G.polydist(P[:, [0, 2]].astype(np.float64), poly).astype(F); ey = np.abs(P[:, 1] - F(yc)) - F(.19)
                return (np.minimum(np.maximum(d, ey), 0) + np.sqrt(np.maximum(d, 0) ** 2 + np.maximum(ey, 0) ** 2)).astype(F)
            base = S.sub(base, hole, k=.030); self.hole = hole
        else:
            seam = S.bez(cr, v3(sk_, my - .045, mz - .006 - .02 * sm), cl, n=12)
            base = S.sub(base, S.tube(seam, .009 + .006 * pr), k=.032 + .014 * pr); self.hole = None
        lowlip = S.tube(self.low_pts + v3(0, 0, -.022), [(.015 + .017 * np.sin(np.pi * t)) * thin + .026 * pu * np.sin(np.pi * t) for t in tt])
        uplip = S.tube(self.up_pts + v3(0, -.004, .015), [(.011 + .011 * np.sin(np.pi * t) - .004 * np.sin(np.pi * t) ** 8) * thin + .022 * pu * np.sin(np.pi * t) for t in tt])
        base = S.union(base, lowlip, k=.030)
        base = S.union(base, uplip, k=.024)
        if pu > .2:                                                    # the little lines round a pursed mouth
            for j, a in enumerate(np.radians((-50, -20, 15, 45, 200, 235, 270, 305, 335))):
                c0 = v3(sk_, my - .02, (mz + lowz) / 2)
                p0 = c0 + v3(np.cos(a) * w * 1.15, 0, np.sin(a) * .085); p1 = c0 + v3(np.cos(a) * w * 1.75, 0, np.sin(a) * .15)
                base = S.sub(base, S.tube(snap(base, [p0, p1]), [.003, .006 * pu]), k=.014)
        dz_ = lowz - .095 - .02 * ch                                    # the dip between his lower lip and chin
        base = S.sub(base, S.tube(snap(base, [(-.13, -.715, dz_ + .01), (0, -.735, dz_), (.13, -.715, dz_ + .01)]), [.008, .013 - .006 * ch, .008]), k=.045)
        if ch > 0:
            base = S.disp(base, lambda P: -.012 * ch * S.fbm(P * 11, 2, 4) * np.exp(-((P - v3(.0, -.62, -.88 - .2 * oc)) ** 2).sum(1) / .02))
        if e['dimple'] > 0:                                             # a dimple on the side his smile goes up (both, if it goes up evenly)
            for s in ((1, -1) if abs(e['skew']) < .1 else ((1,) if e['skew'] > 0 else (-1,))):
                dp = snap(base, [(s * (w + .085) + sk_, -.71, mz + .10 * sm + .02)])[0]
                base = S.sub(base, S.sphere(tuple(dp + v3(s * .012, -.010, 0)), .024), k=.030 * e['dimple'])
        # ---------------------------------------------------------------- eyelids: shells round the eyeball, cut by tilted planes
        self.lid_planes = {}
        for k, c in EYE.items():
            o = e['lid_' + k]; lo = e['low_' + k]; s = -1 if k == 'r' else 1
            ang = np.radians(-58 * (1 - o) + 47 * o)
            tilt = e['tilt_' + k]
            n = S.euler(0, -s * (tilt * 14 + 7), 0) @ v3(0, np.sin(ang), np.cos(ang)); n = norm(n)        # the outer corners droop a little: kind
            sh = S.shell(S.sphere(c, EYE_R + .040), .036)
            up_l = S.inter(sh, S.halfspace(-n, float(-(c @ n))), k=.026)
            up_l = S.inter(up_l, S.sphere(c, EYE_R + .058), k=0)
            angl = np.radians(-46 + 50 * lo)
            m = S.euler(0, s * 6, 0) @ v3(0, -np.sin(angl), -np.cos(angl)); m = norm(m)
            lw = S.inter(S.shell(S.sphere(c, EYE_R + .036), .032), S.halfspace(-m, float(-(c @ m))), k=.022)
            lids = S.union(up_l, lw, k=.011)
            self.lid_planes[k] = (n, m)
            lids = S.inter(lids, S.halfspace((0, 1, 0), float(c[1]) + .11))
            base = S.union(base, lids, k=.028)
            base = S.sub(base, S.sphere(c, EYE_R + .003))
        self.f = base
        self.mouth = (w, mz, lowz, sk_, my, upz)
        # freckles, put on this face's skin
        a, b = FRECKLES[:, 0], FRECKLES[:, 1]
        d = np.stack([np.sin(a) * np.cos(b), -np.cos(a) * np.cos(b), np.sin(b)], 1).astype(F)
        p = FC + d * F(1.1)
        for _ in range(40):
            p = p - d * np.clip(self.f(p), -.05, .2)[:, None] * F(.8)
        self.freckles = (p.astype(F), FRECKLES[:, 2], FRECKLES[:, 3])
        self._hair()
        self._cap()
        self._mask()

    # ==================================================================== hair: a clay cap of combed hair, a side parting
    HC = v3(0, .08, .28)
    PART = -.36                                                        # the parting, as an angle round the head (on his right)

    def hair_angles(self, P):
        d = P - self.HC
        az = np.arctan2(d[:, 0], -d[:, 1]); el = np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1]))
        return az, el

    def hairline(self, az):
        a = np.abs(az)
        h = np.interp(a, [0, .40, .62, .85, 1.05, 1.12, 1.20, 1.28, 1.35, 1.42, 1.62, 1.85, 2.15, 2.45, 2.80, np.pi], [.64, .67, .61, .46, .30, .10, -.15, -.13, .22, .44, .44, -.05, -.50, -.90, -1.04, -1.08])     # short sideburns
        if not self.capped:                                            # a soft fringe, swept off the parting to his left, over his forehead
            f = np.interp(az, [-.42, -.28, 0, .30, .55, .78, .95], [0, .05, .11, .15, .16, .11, 0])
            h = h - f
        return h

    def _hair(self):
        """The hair's solid: thicker on top, a soft wave lifting off the parting at the front (combed flat under the cap)."""
        u = self.skull; uu = self.under; capped = self.capped

        def region(P):
            az, el = self.hair_angles(P); return ((self.hairline(az) - el) * .62).astype(F)

        def thick(P):
            az, el = self.hair_angles(P)
            t = .022 + .075 * np.clip((el - .40) / .60, 0, 1) ** 1.2                                                   # short back and sides, more on top
            if not capped:
                q = np.clip(1 - ((az - .22) / .66) ** 2, 0, 1) * np.clip(1 - ((el - .82) / .32) ** 2, 0, 1)          # the wave over his forehead
                t = t + .135 * q * np.clip((az - self.PART) / .14, 0, 1)
            else:
                t = np.minimum(t, .054)                                                  # under the cap: a little fuller at the sides and nape, so it shows
            fr = 0 if capped else np.interp(az, [-.42, -.28, .80, .95], [0, 1, 1, 0])                                 # the fringe keeps a soft, thick edge
            t = t * np.clip((el - self.hairline(az)) / (.14 - .09 * fr), 0, 1) ** (.55 - .25 * fr)                  # thin at the hairline
            return t.astype(F)

        def hair(P):
            return S.smax(uu(P) - thick(P) - F(.004), region(P), .012)
        self.hair_region = region
        self.hair_f = hair
        if not capped:
            pts = []
            for el in np.linspace(.70, 1.32, 9):
                pts.append(self.HC + 1.2 * v3(np.sin(self.PART) * np.cos(el), -np.cos(self.PART) * np.cos(el), np.sin(el)))
            line = snap(hair, pts, 14)
            self.hair_f = S.sub(hair, S.tube(line, [.012, .016, .018, .018, .016, .014, .012, .010, .008]), k=.018)
            self.part_line = line
        else:
            self.part_line = None

    def hair_flow(self, P):
        """Which way the combed hair lies at P: away from the parting, then down; the fringe forward and across to his left."""
        az, el = self.hair_angles(P)
        side = np.where(az > self.PART, 1.0, -1.0)
        across = np.stack([np.cos(az) * side, np.sin(az) * side, 0 * az], 1)            # round the head, away from the parting
        down = np.stack([0 * az, 0 * az, -np.ones_like(az)], 1)
        back = np.stack([0 * az, np.ones_like(az), 0 * az], 1)
        w_side = np.clip((el - .25) / .5, 0, 1) * np.clip(1 - (np.abs(az) - 2.1) / .6, 0, 1)
        f = across * w_side[:, None] + (down * .9 + back * .25) * (1 - w_side[:, None])
        if not self.capped:
            fr = np.clip((az - self.PART) / .10, 0, 1) * np.clip((.95 - az) / .2, 0, 1) * np.clip((.98 - el) / .25, 0, 1)
            fw = np.stack([np.cos(az) * .75, -np.ones_like(az) * .35, -np.ones_like(az) * .55], 1)
            f = f * (1 - fr[:, None]) + fw * fr[:, None]
        return f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-6)

    # ==================================================================== the cap: navy, a plain black band, a black peak
    CF = v3(0, -.585, .805)                                            # the front of the band's lower edge: high enough to show his brows
    CB = v3(0, .735, .545)                                             # its back

    def _cap(self):
        hair = lambda P: np.minimum(self.under(P), self.hair_f(P))
        n = norm(np.cross((1, 0, 0), self.CB - self.CF)); self.cap_n = n; o = self.CF
        self.cap_o = o
        above = lambda P: (o - P) @ n                                  # < 0 above the lower edge
        shellr = lambda P: S.smin(S.grow(self.skull, .062)(P), hair(P) - F(.030), .02)
        R = S.rot((1, 0, 0), float(np.degrees(np.arctan2(n[1], n[2]))) - 7.0)              # the crown tips up at the front
        crown = S.ellip((0, .10, 1.125), (.742, .835, .118), R)
        body = S.union(shellr, crown, k=.30)
        top = lambda P: S.smax(body(P), above(P).astype(F), .012)
        BH = .225
        self.cap_band = lambda P: S.smax(top(P), ((P - o) @ n - F(BH)).astype(F), .006)
        self.cap_crown = lambda P: S.smax(top(P), (F(BH) - (P - o) @ n).astype(F), .006)
        self.cap_solid = top
        # the peak: a stiff curved visor out of the front of the band, angled down
        yc, rx, ry = .07, .585, .680
        self.peak_ell = (yc, rx, ry)

        def peak(P):
            q = P - o; h = q @ n
            r = np.sqrt((P[:, 0] / rx) ** 2 + ((P[:, 1] - yc) / ry) ** 2)
            out = (r - 1) * .66                                         # how far in front of the band
            front = np.clip(-(P[:, 1] - yc) / ry, 0, 1)
            oo = np.maximum(out, 0)
            hs = -.46 * oo - .32 * oo ** 2 - .004 - .20 * (P[:, 0] / rx) ** 2 * oo
            plate = np.abs(h - hs) - F(.019)
            ext = .47 * front ** 1.4 - .02                                # its front edge: deepest in the middle, nothing at the sides
            lim = np.maximum(out - ext, -out - .03)
            lim = np.maximum(lim, (P[:, 1] - (yc - .25)).astype(F))      # only the front
            return S.smax(plate.astype(F), lim.astype(F), .012)
        self.cap_peak = peak
        # the chin strap across the front, just above the peak, and its two buttons
        a = np.linspace(-1.02, 1.02, 25)
        pts = np.stack([np.sin(a) * rx, yc - np.cos(a) * ry, np.zeros_like(a)], 1)
        pts[:, 2] = o[2] - (pts[:, 1] - o[1]) * (n[1] / n[2]) + .055 / n[2]
        dirs = np.stack([np.sin(a), -np.cos(a), np.zeros_like(a)], 1)
        p = pts - dirs * .4
        for _ in range(60):                                             # out from inside the head until it sits on the band
            d = self.cap_band(p.astype(F)); p = p + dirs * np.clip(-d, 0, .05)[:, None] * .9 + dirs * (d > -1e-3)[:, None] * 0
        self.strap = (p + dirs * .012).astype(F)
        self.strap_btn = [self.strap[0], self.strap[-1]]

    # ==================================================================== the masks he knitted (bandit: the film's; balaclava: kept as an option)
    OC = v3(0, .28, .05)

    def q_of(self, P, yaw=0.0):
        """Angular map of the face as seen from OC: (across, up), about one head unit per radian at the face."""
        d = P - self.OC
        if yaw: d = d @ S.rot((0, 0, 1), yaw)
        return np.stack([np.arctan2(d[:, 0], -d[:, 1]), np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1]))], 1)

    def _qgrid(self, polys, QG=1.25, QN=401):
        """Signed distance (in face radians) to the nearest of these outlines, kept on a grid and looked up."""
        qs = np.linspace(-QG, QG, QN); QX, QZ = np.meshgrid(qs, qs, indexing='ij'); Pq = np.stack([QX.ravel(), QZ.ravel()], 1)
        grid = np.min(np.stack([G.polydist(Pq, h) for h in polys]), 0).reshape(QN, QN).astype(F)

        def look(q):
            q = (q + QG) * ((QN - 1) / (2 * QG)); q = np.clip(q, 0, QN - 1.001)
            i = q.astype(np.int32); f = (q - i).astype(F); x, z = i[:, 0], i[:, 1]
            a = grid[x, z] * (1 - f[:, 1]) + grid[x, z + 1] * f[:, 1]; b = grid[x + 1, z] * (1 - f[:, 1]) + grid[x + 1, z + 1] * f[:, 1]
            return (a * (1 - f[:, 0]) + b * f[:, 0]).astype(F)
        return look

    @staticmethod
    def blob(c, rx, rz, rot, wob, ph, n=40):
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        r = 1 + wob * np.sin(3 * t + ph) + .6 * wob * np.sin(5 * t + 2 * ph)
        x, z = rx * r * np.cos(t), rz * r * np.sin(t); a = np.radians(rot)
        return np.stack([c[0] + x * np.cos(a) - z * np.sin(a), c[1] + x * np.sin(a) + z * np.cos(a)], 1).astype(np.float64)

    def _mask(self):
        self.mask = None
        if not self.mask_kind: return
        uu = S.union(self.under, S.tube([(0, -.62, .26), (.003, -.84, .0), (.006, -.99, -.15)], [.07, .10, .115], k=.04), k=.10)     # knit bridges his nose
        self.mask_under = uu
        if self.mask_kind == 'balaclava': self._balaclava(uu)
        else: self._bandit(uu)

    def _bandit(self, uu):
        """A domino mask, knitted flat and badly: it sits crooked, one eye hole big and round, the other small and low, the edges
        curling the way stocking stitch does; tied at the back with two bits of yarn that don't match (the blue ran out)."""
        ro = np.radians(BANDIT_TILT); c_, s_ = np.cos(ro), np.sin(ro)

        def qq(P):
            q = self.q_of(P) - BANDIT_OFF
            return np.stack([q[:, 0] * c_ + q[:, 1] * s_, -q[:, 0] * s_ + q[:, 1] * c_], 1)
        L = [(0, .528), (.150, .588), (.330, .626), (.510, .608), (.672, .548), (.812, .456), (.918, .352), (.975, .255), (.950, .166), (.848, .096),
             (.690, .030), (.505, .002), (.352, .012), (.232, .052), (.138, .108), (.066, .160), (0, .184)]
        Rr = [(-x * .955, z - .012 + .010 * np.sin(5 * x)) for x, z in L[::-1][1:-1]]
        outline = np.array(L + Rr, np.float64)
        outline = G.smooth_poly(outline, 5)
        t = np.linspace(0, 2 * np.pi, len(outline), endpoint=False)
        outline = outline + np.stack([.006 * np.sin(t * 9 + .4), .007 * np.sin(t * 7 + 1.3)], 1)
        holes = [self.blob((.318, .338), .236, .240, 0, .030, .4), self.blob((-.290, .296), .186, .202, -16, .040, 2.2)]
        self.mask_outline, self.mask_holes = outline, holes
        reg = self._qgrid([outline]); hol = self._qgrid(holes)
        LX, LW, L0, L1 = LADDER                                        # a dropped stitch that ran: a ladder up his left wing, open to the skin

        def ladder(q):
            dx = np.abs(q[:, 0] - LX) - LW / 2; dz = np.abs(q[:, 1] - (L0 + L1) / 2) - (L1 - L0) / 2
            return (np.minimum(np.maximum(dx, dz), 0) + np.sqrt(np.maximum(dx, 0) ** 2 + np.maximum(dz, 0) ** 2)).astype(F)

        def cover(P):                                                  # < 0 where the knit lies on him
            q = qq(P); d = np.maximum(np.maximum(reg(q), -hol(q)), -ladder(q))
            return np.where((P[:, 1] - self.OC[1]) > -.25, F(1.0), d).astype(F)
        GAP, MT, RR, RH = .007, .044, .030, .026

        def cover_main(P):                                             # the outline and the eye holes (their edges curl)
            q = qq(P); d = np.maximum(reg(q), -hol(q))
            return np.where((P[:, 1] - self.OC[1]) > -.25, F(1.0), d).astype(F)

        def knit(P, hollow=True):
            u = uu(P); ho = cover_main(P)
            solid = S.smax(u - F(GAP + MT), ho, .007)
            body = np.maximum(solid, -(u - F(GAP))) if hollow else solid
            roll = np.sqrt(ho ** 2 + (u - F(GAP + RH)) ** 2) - F(RR)
            k_ = S.smin(body, roll, .012)
            return S.smax(k_, -ladder(qq(P)), .004)                    # the run stays open: no curl fills it
        self.mask, self.mask_solid, self.mask_cover = knit, lambda P: knit(P, False), cover
        self.mask_q = qq

        def surf(qp, lift):                                            # mask space -> a point on the knit
            a_, b_ = qp[0], qp[1]; qa = np.array([a_ * c_ - b_ * s_, a_ * s_ + b_ * c_]) + BANDIT_OFF
            d = v3(np.sin(qa[0]) * np.cos(qa[1]), -np.cos(qa[0]) * np.cos(qa[1]), np.sin(qa[1])); p = self.OC + d * F(1.2)
            for _ in range(40):
                p = p - d * F(np.clip(float(uu(p[None])[0]) - lift, -.05, .2) * .8)
            return p
        self.rungs = []                                                # the ladder's rungs: the loose strands left across the run
        rh = BGAUGE * .74
        for j in range(int((L1 - L0) / rh)):
            zq = L0 + (j + .55) * rh
            self.rungs.append(np.array([surf((LX + s * (LW / 2 + .012), zq + .004 * s), GAP + MT * .55) for s in np.linspace(-1, 1, 5)]))
        self.mask_box = ((-1.05, -1.12, -.20), (1.05, .12, .92))
        # the ties: from each wing over his ear to a knot at the back, two tails hanging
        hs = lambda P: np.minimum(self.under(P), self.hair_f(P))
        ends = []
        for sx, i in ((1, 0), (-1, -1)):
            tip = outline[np.argmax(outline[:, 0] * sx)]
            a, b = tip[0], tip[1]                                      # back from mask space to a direction from OC
            qa = np.array([a * c_ - b * s_, a * s_ + b * c_]) + BANDIT_OFF
            d = v3(np.sin(qa[0]) * np.cos(qa[1]), -np.cos(qa[0]) * np.cos(qa[1]), np.sin(qa[1]))
            p = self.OC + d * F(1.2)
            for _ in range(40):
                p = p - d * F(np.clip(float(uu(p[None])[0]), -.05, .2) * .8)
            ends.append(p - d * F(.035))
        knot = v3(-.035, .770, .610)
        self.ties = []
        for sx, w0 in ((1, ends[0]), (-1, ends[1])):
            way = [w0, w0 + v3(sx * .035, .10, .14), v3(sx * .548, .03, .565), v3(sx * .532, .17, .672), v3(sx * .425, .43, .712), v3(sx * .215, .668, .672), knot + v3(sx * .045, -.01, .0)]
            path = S.catmull(way, 8)
            path[2:-1] = snap(hs, path[2:-1], 12, off=.026)
            self.ties.append(path)
        tails = []
        for j, (dx, ln) in enumerate(((-.08, .64), (.11, .54))):            # long tails: the knot's too big and the ends too long
            way = [knot + v3(dx * .2, .02, -.03), knot + v3(dx * .6, .07, -.16), knot + v3(dx, .05, -ln * .55), knot + v3(dx * 1.3, -.01, -ln)]
            path = S.catmull(way, 8)
            path[1:] = snap(hs, path[1:], 12, off=.024)
            tails.append(path)
        self.tails, self.knot = tails, knot

    def _balaclava(self, uu):
        """The other idea, kept: a balaclava, crooked, three uneven holes, his ears out through two more."""
        holes = [self.blob((.300, .330), .262, .262, 0, .035, .3), self.blob((-.268, .300), .198, .225, -14, .045, 1.9), self.blob((-.035, -.468), .262, .158, -6, .030, .8)]
        self.mask_holes = holes
        look = self._qgrid(holes)

        def face(P):
            d = look(self.q_of(P, TWIST))
            return np.where((P[:, 1] - self.OC[1]) > 0, F(1.0), d)
        ECn = v3(0, .06, .14)

        def earhole(P):
            out = np.full(len(P), 9.0, F)
            for k, (root, c, R) in self.ear_root.items():
                ax = norm(root + (c - root) * .25 - ECn)
                d = P - ECn; Ln = S._len(d); dn = d / Ln[:, None]
                up = v3(0, 0, 1); side = norm(np.cross(ax, up)); upp = np.cross(side, ax)
                x = dn @ side; z = dn @ upp; fwd = dn @ ax
                a = np.sqrt((x / .21) ** 2 + ((z + .02) / .37) ** 2)
                out = np.minimum(out, np.where(fwd > 0, (a - 1) * .21 * Ln, F(9)).astype(F))
            return out
        holes_f = lambda P: np.minimum(face(P), earhole(P))
        GAP, MT, RR, RH = .008, .050, .040, .034
        top = v3(.05, .10, 1.13)

        def knit(P, hollow=True):
            u = uu(P); ho = holes_f(P)
            solid = S.smax(u - F(GAP + MT), -ho, .007)
            body = np.maximum(solid, -(u - F(GAP))) if hollow else solid
            roll = np.sqrt(ho ** 2 + (u - F(GAP + RH)) ** 2) - F(RR)
            k_ = S.smin(body, roll, .014)
            nub = S.cone(tuple(top), tuple(top + v3(.03, -.02, .12)), .075, .040)(P)
            k_ = S.smin(k_, nub, .03)
            return S.smax(k_, (F(-1.62) - P[:, 2]).astype(F), .01)
        self.mask, self.mask_solid = knit, lambda P: knit(P, False)
        self.mask_cover = lambda P: -holes_f(P)
        self.mask_q = lambda P: self.q_of(P, TWIST)
        self.mask_box = ((-1.05, -1.15, -1.70), (1.05, 1.05, 1.32))
        self.ties, self.tails, self.knot, self.rungs = [], [], None, []

    def knit_uv(self, P):
        if self.mask_kind == 'bandit':                                 # knitted flat, back and forth: rows run across his face
            q = self.mask_q(P)
            u = q[:, 0] * 1.0 + .012 * S.fbm(P * 2.1, 2, 61)
            v = q[:, 1] * 1.0 + .020 * np.sin(q[:, 0] * 3.1 + .5) + .014 * S.fbm(P * 1.6, 2, 63)
            v = v * (1 + .08 * S.fbm(P * 1.1, 2, 65))
            return np.stack([u, v], 1)
        return knit_uv(P @ S.rot((0, 0, 1), TWIST))

    def knit_disp(self, P, N):
        """Big V stitches outside, curled edges, and the lumps of the first thing he ever knitted."""
        h, row, col = knit_cells(self.knit_uv(P), BGAUGE if self.mask_kind == 'bandit' else GAUGE)
        out = np.clip((N * S.grad(self.mask_under, P, .01)).sum(1) * 2, 0, 1)
        d = .0115 * (h - .38)
        ho = self.mask_cover(P)
        rim = np.clip(1 - np.abs(ho) / .045, 0, 1)
        q = self.mask_q(P); ph = np.arctan2(q[:, 1], q[:, 0])
        rib = .0060 * np.sin(ph * 70 + 3 * S.fbm(P * 3, 2, 71)) ** 2
        d = d * (1 - rim) + rib * rim
        ladder = np.exp(-((col % 400) - 9.0) ** 2 / .8) * (row > 3) * (row < 9)                     # a dropped stitch, run down a few rows
        d = d - .009 * ladder
        if self.mask_kind != 'bandit':
            z = P[:, 2]
            bunch = np.clip((-.70 - z) / .2, 0, 1) * np.clip(1 - np.abs(z + 1.20) / .45, 0, 1)
            d = d + .015 * bunch * np.sin(z * 30 + .9 * np.sin(np.arctan2(P[:, 0], -P[:, 1]) * 3 + 1.0)) * (1 - rim)
        return ((d + .010 * S.fbm(P * 2.4, 2, 73) + .004 * S.fbm(P * 6.5, 2, 75)) * out).astype(F)

    def mask_paint(self, P, N):
        h, row, col = knit_cells(self.knit_uv(P), BGAUGE if self.mask_kind == 'bandit' else GAUGE)
        c = np.tile(np.array(S.srgb(MASK_COL)), (len(P), 1))
        if self.mask_kind != 'bandit':
            rr = row + (np.arctan2(P[:, 0], -P[:, 1]) > 1.9).astype(int)
            c[(rr >= STRIPE[0]) & (rr < STRIPE[1])] = np.array(S.srgb(TIE2_COL))
        rng = np.random.default_rng(5); jit = rng.normal(size=4096) * .050
        c = c * (1 + jit[(row * 131 + col * 31) % 4096][:, None])
        c = c * (.76 + .26 * h[:, None])
        ladder = np.exp(-((col % 400) - 9.0) ** 2 / .8) * (row > 3) * (row < 9)
        c = c * (1 - .35 * ladder[:, None])
        c = c * (1 + .07 * S.fbm(P * 3, 2, 77)[:, None])
        return np.clip(c, 0, 1)

    # ==================================================================== where the wool goes
    def brow_path(self, k, n=12):
        e = self.E; s = -1 if k == 'r' else 1; b, t = e['brow_' + k], e['tilt_' + k]
        z = .470 + .120 * b
        p = [(s * .085, -.700, z - .025 - .13 * t), (s * .225, -.722, z + .035 - .02 * t), (s * .365, -.668, z + .040 + .05 * t), (s * .475, -.570, z - .025 + .09 * t)]
        return S.catmull(p, n)
    BROW_R = (.024, .037, .032, .014)

    # ==================================================================== paint
    def paint(self, P, N):
        srgb = S.srgb
        c = np.tile(np.array(srgb('#edb393')), (len(P), 1))
        rosy = np.array(srgb('#e0806c')); lip = np.array(srgb('#c3705f')); lid = np.array(srgb('#d99a86')); frk = np.array(srgb('#a9573a'))

        def blob(p, r):
            d = P - v3(*p); return np.exp(-(d * d).sum(1) / (r * r))[:, None]
        n = S.fbm(P * 3.1, 3, 8)[:, None]; n2 = S.fbm(P * 9, 2, 21)[:, None]
        c = c * (1 + .07 * n) * (1 + .04 * n2)
        ck = self.E['cheek']
        for p, r, a in (((-.36, -.66, -.10 + .08 * ck), .22, .55), ((.36, -.66, -.09 + .08 * ck), .22, .55), ((.01, -1.06, -.15), .12, .45), ((0, -.70, -.88), .16, .18)):
            c = c + (rosy - c) * blob(p, r) * np.clip(a + .20 * n2 + .10 * n, 0, 1)
        for k, (root, cc, R) in self.ear_root.items():                 # ears go pink
            c = c + (rosy - c) * blob(tuple(cc), .30) * .28
        for k in EYE:
            c = c + (lid - c) * blob(EYE[k] + v3(0, -.10, .13), .12) * .35
        fp, fr, fs = self.freckles
        acc = np.zeros(len(P), F)
        for i in range(len(fp)):
            d2 = ((P - fp[i]) ** 2).sum(1); acc = np.maximum(acc, fs[i] * np.exp(-d2 / (fr[i] * fr[i])))
        c = c + (frk - c) * (np.clip(acc * 1.15, 0, 1) * .90)[:, None]
        lz = np.min(np.stack([np.linalg.norm(P - (q + np.array([0, 0, -.022])), axis=1) for q in self.low_pts]), 0)
        uz = np.min(np.stack([np.linalg.norm(P - (q + np.array([0, -.004, .014])), axis=1) for q in self.up_pts]), 0)
        c = c + (lip - c) * (np.clip(1.25 - np.minimum(lz, uz * 1.15) / .040, 0, 1) * .70)[:, None]
        if self.hole is not None:
            inside = np.clip(1.2 - np.abs(self.hole(P)) / .030, 0, 1) * np.clip((P[:, 1] - (self.mouth[4] + .03)) / .05, 0, 1)
            c = c + (np.array(srgb('#3a0e10')) - c) * inside[:, None]
        hz = np.clip(1 - self.hair_region(P) / .08, 0, 1) * np.clip((P[:, 1] + .2) / .3, 0, 1) * (P[:, 2] > -.5)      # scalp under the hair at the back
        c = c + (np.array(srgb('#8a6248')) - c) * (hz * .6)[:, None]
        return np.clip(c, 0, 1)

    def hair_paint(self, P, N):
        srgb = S.srgb
        c = np.tile(np.array(srgb('#86603f' if self.capped else '#6b4a32')), (len(P), 1))   # under the cap: the mid auburn-brown it reads as without it
        az, el = self.hair_angles(P)
        n = S.fbm(P * 4, 3, 31)[:, None]
        c = c * (1 + .14 * n)
        sun = np.clip((el - .6) / .6, 0, 1)[:, None]                    # lighter on top, where the sun gets it
        c = c + (np.array(srgb('#9a7150')) - c) * sun * .45
        return np.clip(c, 0, 1)
