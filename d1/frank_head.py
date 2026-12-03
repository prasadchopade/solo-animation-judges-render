# Direction 1, the pilot's contestant: the head. A pear of a head, chin up, a nose like a doorknob, a proud moustache.
# Head units: about 2 tall, centre at the cheekbones, facing -Y. Every expression is a fresh sculpt (replacement faces).
import numpy as np
from jl import sdf as S
from jl.sdf import F, v3, norm

# l = his left = +X (picture right); r = -X
NEUTRAL = dict(
    lid_r=.52, lid_l=.46,          # 0 shut .. 1 wide open (upper lid)
    low_r=.22, low_l=.20,          # lower lid push
    brow_r=.00, brow_l=.10,        # brow height
    tilt_r=.00, tilt_l=.00,        # brow slant: + inner end down (angry), - inner end up (worried)
    open=.0, wide=.0, smile=.35, skew=.06,
    cheek=.20, chin=.0, nose=.0, gaze=(0.0, 0.0), puff=0.0, tongue=0.0)

EXPR = dict(
    smug=dict(lid_r=.40, lid_l=.46, low_r=.42, low_l=.38, brow_r=-.08, brow_l=.62, tilt_l=-.25, smile=1.05, wide=.50, cheek=.75, skew=1.0, open=.26, gaze=(0., -.05)),
    oath=dict(lid_r=.66, lid_l=.80, low_r=.20, low_l=.14, brow_r=.06, brow_l=.58, tilt_r=-.10, tilt_l=-.25, smile=.95, wide=.42, open=.36, skew=.12, cheek=.75, gaze=(.46, .0)),
    beam=dict(lid_r=.70, lid_l=.71, low_r=.94, low_l=.93, brow_r=.62, brow_l=.70, tilt_r=-.15, tilt_l=-.15, open=.82, wide=.85, smile=1.1, cheek=1.0, skew=.0),
    outrage=dict(lid_r=.95, lid_l=.98, low_r=.05, low_l=.05, brow_r=.02, brow_l=-.02, tilt_r=.90, tilt_l=.95, open=.92, wide=.75, smile=-.80, cheek=.1, skew=-.05, puff=.35),
    innocent=dict(lid_r=.94, lid_l=.95, low_r=.0, low_l=.0, brow_r=.74, brow_l=.76, tilt_r=-.55, tilt_l=-.55, open=.30, wide=-.95, smile=.0, gaze=(-.02, .40), cheek=.20, skew=0),
    sideeye=dict(lid_r=.62, lid_l=.64, low_r=.22, low_l=.20, brow_r=-.26, brow_l=-.20, tilt_r=.45, tilt_l=.40, gaze=(.64, .02), smile=-.75, wide=-.20, skew=.15, open=.10, cheek=-.1),
    caught=dict(lid_r=1.04, lid_l=1.02, low_r=.0, low_l=.0, brow_r=.66, brow_l=.50, tilt_r=-1.0, tilt_l=-.85, open=.66, wide=1.05, smile=-.55, gaze=(.34, -.08), cheek=-.1, skew=.10, grit=1),
    laugh=dict(lid_r=.655, lid_l=.645, low_r=1.12, low_l=1.12, brow_r=.36, brow_l=.30, tilt_r=-.20, tilt_l=-.15, open=1.05, wide=.42, smile=.95, cheek=1.1, skew=-.04),
    touched=dict(lid_r=.88, lid_l=.90, low_r=.46, low_l=.48, brow_r=.50, brow_l=.48, tilt_r=-1.05, tilt_l=-.95, open=.16, wide=.10, smile=.40, gaze=(.02, .10), cheek=.45, chin=.8, tear=1),
    oh=dict(lid_r=1.06, lid_l=1.08, low_r=.0, low_l=.0, brow_r=1.0, brow_l=.96, tilt_r=-.15, tilt_l=-.10, open=1.15, wide=-.85, smile=-.1, cheek=-.15),
    # Gate 2: the opening (warm and honest, a little nervous; or a sideways glance), one face per lie, and the truth
    warm=dict(lid_r=.80, lid_l=.83, low_r=.30, low_l=.28, brow_r=.34, brow_l=.42, tilt_r=-.52, tilt_l=-.46, open=.20, wide=.30, smile=.72, skew=.10, cheek=.55, gaze=(.02, .0)),
    open_=dict(lid_r=.755, lid_l=.775, low_r=.40, low_l=.38, brow_r=.30, brow_l=.36, tilt_r=-.40, tilt_l=-.36, open=.16, wide=.34, smile=.86, skew=.06, cheek=.66, gaze=(-.135, .0)),
    glance=dict(lid_r=.72, lid_l=.80, low_r=.22, low_l=.18, brow_r=.16, brow_l=.40, tilt_r=-.28, tilt_l=-.28, open=.18, wide=.25, smile=.55, skew=.10, cheek=.45, gaze=(.46, .0)),
    quick=dict(lid_r=.95, lid_l=.98, low_r=.12, low_l=.10, brow_r=.62, brow_l=.70, tilt_r=-.25, tilt_l=-.20, open=.46, wide=.60, smile=.95, skew=.0, cheek=.60, gaze=(.02, .02)),
    pious=dict(lid_r=.66, lid_l=.68, low_r=.16, low_l=.16, brow_r=.62, brow_l=.66, tilt_r=-.70, tilt_l=-.66, open=.24, wide=-.10, smile=.40, skew=.0, cheek=.30, gaze=(.0, .46)),
    grin=dict(lid_r=.86, lid_l=.90, low_r=.55, low_l=.50, brow_r=.60, brow_l=.52, tilt_r=-.55, tilt_l=-.48, open=.52, wide=1.05, smile=.85, skew=.05, cheek=.80, gaze=(.06, .0), grit=1),
    sheep=dict(lid_r=.72, lid_l=.75, low_r=.26, low_l=.24, brow_r=.36, brow_l=.40, tilt_r=-.85, tilt_l=-.80, open=.18, wide=.05, smile=.55, skew=.12, cheek=.45, gaze=(-.04, -.20)),
    pinch=dict(lid_r=.46, lid_l=.80, low_r=.60, low_l=.22, brow_r=.00, brow_l=.58, tilt_r=-.10, tilt_l=-.30, open=.20, wide=.20, smile=.90, skew=.55, cheek=.75, gaze=(.02, .0)),
    starred=dict(lid_r=.96, lid_l=.98, low_r=.10, low_l=.10, brow_r=.80, brow_l=.86, tilt_r=-.35, tilt_l=-.30, open=.34, wide=-.10, smile=.55, skew=.0, cheek=.35, gaze=(.0, -.22), cross=.42),
    think=dict(lid_r=.90, lid_l=.96, low_r=.10, low_l=.0, brow_r=-.22, brow_l=.84, tilt_r=.55, tilt_l=-.35, gaze=(-.40, .46), smile=-.10, skew=-1.1, wide=-.55, open=.18, cheek=.15),
)


def expr(name, **kw):
    e = dict(NEUTRAL); e.update(EXPR[name] if isinstance(name, str) else name); e.update(kw)
    return e


EYE_R = .185
EYE = {'r': v3(-.275, -.585, .262), 'l': v3(.270, -.580, .278)}      # not quite level


class Head:
    def __init__(self, E):
        self.E = E; e = E
        ck, sm = e['cheek'], e['smile']
        skull = S.ellip((.01, .06, .42), (.625, .700, .600))
        jaw = S.ellip((-.01, -.02, -.36), (.845 + .03 * max(sm, 0), .730, .560))
        base = S.union(skull, jaw, k=.50)
        # face mass, cheeks, jowls, double chin
        for s, off in ((-1, .00), (1, .015)):
            base = S.union(base, S.ellip((s * (.47 + .04 * ck), -.515 - .05 * ck, -.10 + .13 * ck + off), (.270 + .03 * ck, .235, .235 + .02 * ck)), k=.20)
            base = S.union(base, S.ellip((s * .56, -.375, -.52 + .05 * ck), (.315 + .05 * e['puff'], .330, .290)), k=.22)
        base = S.union(base, S.ellip((0, -.40, -.83), (.56, .40, .24)), k=.16)
        oc = e['open']
        chz = -.685 - .21 * oc
        base = S.union(base, S.ellip((.015 + .03 * e['skew'], -.670 + .04 * oc, chz), (.225, .175, .155)), k=.14)
        # brow ridge, and the dent at the root of the nose
        for s, b in ((-1, e['brow_r']), (1, e['brow_l'])):
            z0 = .455 + .10 * b
            base = S.union(base, S.tube([(s * .12, -.615, z0 - .02), (s * .30, -.625, z0 + .03), (s * .50, -.500, z0 - .02)], [.075, .085, .06]), k=.12)
        # sockets
        for k, c in EYE.items():
            s = -1 if k == 'r' else 1
            base = S.sub(base, S.ellip(c + v3(0, -.13, .0), (.205, .17, .185)), k=.13)
        # bags under the eyes
        for k, c in EYE.items():
            base = S.union(base, S.tube([c + v3(-.15, -.055, -.185), c + v3(0, -.115, -.225), c + v3(.15, -.055, -.185)], [.035, .050, .035]), k=.075)
        # the nose
        nw = e['nose']
        tip = v3(.030, -1.050 - .02 * nw, -.080)
        base = S.union(base, S.tube([(0, -.585, .34), (-.012, -.740, .175), (.005, -.900, .035), tip], [.085, .115, .150, .215], k=.03), k=.10)
        base = S.union(base, S.ellip(tip, (.235, .215, .205)), k=.06)
        for s, d in ((-1, .0), (1, .012)):
            base = S.union(base, S.ellip((s * (.205 + .02 * nw) + .02, -.895, -.135 + d), (.135, .155, .120)), k=.06)
        for s in (-1, 1):
            base = S.sub(base, S.ellip((s * .105 + .025, -.985, -.262), (.058, .075, .060)), k=.04)
        # folds from the nose round the moustache
        for s in (-1, 1):
            fold = S.tube([(s * .245, -.800, -.150), (s * (.395 + .03 * ck), -.690, -.270 + .05 * ck), (s * (.430 + .05 * ck), -.585, -.430)], [.018, .024, .014])
            base = S.sub(base, fold, k=.085)
        # upper lip mound (the moustache sits on it)
        base = S.union(base, S.ellip((.01, -.700, -.335), (.330, .155, .150)), k=.12)
        # ears: rim, bowl, lobe
        for s, zz, tw in ((-1, .06, 0), (1, .03, 6)):
            R = S.euler(0, s * 10, s * (22 + tw))
            c = v3(s * .755, .085, zz)
            ear = S.ellip(c, (.085, .235, .305), R)
            ear = S.union(ear, S.ellip(c + R @ v3(s * .01, -.06, -.235), (.075, .120, .125), R), k=.10)
            bowl = S.ellip(c + R @ v3(s * .085, -.045, .02), (.075, .145, .195), R)
            ear = S.sub(ear, bowl, k=.06)
            rim = [c + R @ v3(s * .055, .235 * np.sin(a) * .88, .305 * np.cos(a) * .92) for a in np.radians(np.linspace(-70, 165, 14))]
            ear = S.union(ear, S.tube(rim, .038), k=.045)
            ear = S.union(ear, S.ellip(c + R @ v3(s * .060, -.150, -.035), (.040, .050, .075), R), k=.04)
            base = S.union(base, ear, k=.075)
        # mouth
        w = .245 + .13 * e['wide']; mz = -.500 - .04 * oc; sk = e['skew'] * .10
        my = -.742
        cl = v3(w + sk, my + .10 + .05 * abs(e['wide']), mz + .075 * sm + .05 * e['skew']); cr = v3(-w + sk, my + .10 + .05 * abs(e['wide']), mz + .075 * sm - .05 * e['skew'])
        lowz = mz - .035 - .285 * oc - .03 * max(sm, 0)
        low = v3(sk, my - .010 + .035 * oc, lowz)
        self.lip_pts = S.bez(cr, low * 2 - (cr + cl) / 2, cl, n=12)
        if oc > .02:
            hole = S.ellip((sk, my + .02, (mz + lowz) / 2 + .035), (w * .86, .26, max((mz - lowz) * .54 + .02, .03)))
            base = S.sub(base, hole, k=.05); self.hole = hole
        else:
            base = S.sub(base, S.tube(S.bez(cr, v3(sk, my - .05, mz - .02 - .03 * sm), cl, n=10), .012), k=.05)
        lowlip = S.tube(self.lip_pts, [.045 + .030 * np.sin(np.pi * t) for t in np.linspace(0, 1, 12)])
        base = S.union(base, S.move(lowlip, (0, .0, -.035)), k=.045)
        if e['chin'] > 0:                                              # a wobbling chin
            base = S.disp(base, lambda P: -.016 * e['chin'] * S.fbm(P * 9, 2, 4) * np.exp(-((P - v3(.02, -.68, -.66)) ** 2).sum(1) / .03))
        # frown lines on the forehead
        up = max(e['brow_r'], e['brow_l'], 0)
        if up > .22:
            for i, z in enumerate((.66, .765, .86)):
                ln = S.tube(S.bez((-.34, -.52, z - .03), (0.02, -.68, z + .035), (.35, -.50, z - .02), n=9), [.006 + .012 * np.sin(np.pi * t) for t in np.linspace(0, 1, 9)])
                base = S.sub(base, ln, k=.05 * min(1, up * 1.6))
        an = max(e['tilt_r'], e['tilt_l'], 0)
        if an > .2:
            for s in (-1, 1):
                base = S.sub(base, S.tube([(s * .045, -.70, .36), (s * .060, -.71, .50)], [.012, .006]), k=.055 * an)
        # eyelids: shells round the eyeball, cut by a tilted plane
        for k, c in EYE.items():
            o = e['lid_' + k]; lo = e['low_' + k]; s = -1 if k == 'r' else 1
            ang = np.radians(-58 * (1 - o) + 47 * o)                    # where the rim sits: + above straight ahead, - below
            tilt = e['tilt_' + k]
            n = S.euler(0, -s * (tilt * 16 + 5), 0) @ v3(0, np.sin(ang), np.cos(ang))        # keep what lies above the plane
            n = v3(*n); n = n / np.linalg.norm(n)
            sh = S.shell(S.sphere(c, EYE_R + .052), .050)
            up_l = S.inter(sh, S.halfspace(-n, float(-(c @ n))), k=.030)
            up_l = S.inter(up_l, S.sphere(c, EYE_R + .07), k=0)
            angl = np.radians(-46 + 50 * lo)
            m = S.euler(0, s * 6, 0) @ v3(0, -np.sin(angl), -np.cos(angl))
            m = v3(*m); m = m / np.linalg.norm(m)
            lw = S.inter(S.shell(S.sphere(c, EYE_R + .046), .044), S.halfspace(-m, float(-(c @ m))), k=.026)
            lids = S.union(up_l, lw, k=.012)
            lids = S.inter(lids, S.halfspace((0, 1, 0), float(c[1]) + .12))
            base = S.union(base, lids, k=.030)
            base = S.sub(base, S.sphere(c, EYE_R + .003))
        neck = S.cone((0, .12, -.60), (0, .16, -1.20), .46, .42)
        base = S.union(base, neck, k=.16)
        self.f = base
        self.mouth = (w, mz, lowz, sk, my)

    # -------------------------------------------------------------- where the wool goes
    def brow_path(self, k, n=14):
        e = self.E; s = -1 if k == 'r' else 1; b, t = e['brow_' + k], e['tilt_' + k]
        z = .500 + .165 * b
        p = [(s * .095, -.725 + .02 * t, z - .02 - .175 * t), (s * .26, -.745, z + .055 - .03 * t), (s * .43, -.665, z + .055 + .06 * t), (s * .585, -.520, z - .035 + .125 * t)]
        return S.catmull(p, n)

    def mous_path(self, k, n=16):
        e = self.E; s = -1 if k == 'r' else 1; sm = e['smile']; sk = e['skew']
        up = .16 * sm + s * .05 * sk - .05 * e['open']; wd = .05 * e['wide']
        p = [(s * .035 + .02 * sk, -.900, -.300), (s * .205 + .03 * sk, -.955, -.385), (s * .440 + wd, -.850, -.430 + .35 * up), (s * .690 + wd, -.660, -.390 + .85 * up),
             (s * (.900) + wd, -.540, -.255 + 1.30 * up), (s * (.965) + wd, -.535, -.105 + 1.45 * up)]
        return S.catmull(p, n)
    MOUS_R = (.105, .185, .165, .115, .062, .020)
    BROW_R = (.055, .085, .075, .035)

    # -------------------------------------------------------------- paint
    def paint(self, P, N):
        srgb = S.srgb
        c = np.tile(np.array(srgb('#e3a67e')), (len(P), 1))
        red = np.array(srgb('#c4604a')); pale = np.array(srgb('#f0cdb0')); lip = np.array(srgb('#b4574c')); shade = np.array(srgb('#b58a76'))

        def blob(p, r):
            d = P - v3(*p); return np.exp(-(d * d).sum(1) / (r * r))[:, None]
        n = S.fbm(P * 3.1, 3, 8)[:, None]; n2 = S.fbm(P * 9, 2, 21)[:, None]
        c = c * (1 + .10 * n) * (1 + .05 * n2)
        self_in = np.clip(1.2 - np.abs(self.hole(P)) / .030, 0, 1)[:, None] * np.clip((P[:, 1] - (self.mouth[4] + .02)) / .05, 0, 1)[:, None] if self.E['open'] > .02 else 0.0
        for p, r, a in (((-.50, -.66, -.06), .27, .80), ((.50, -.66, -.05), .27, .85), ((.03, -1.16, -.10), .27, .85), ((-.80, .05, .05), .30, .45), ((.80, .05, .05), .30, .45), ((0, -.75, -.80), .25, .22)):
            c = c + (red - c) * blob(p, r) * np.clip(a + .25 * n2 + .12 * n, 0, 1)
        c = c + (pale - c) * blob((0, -.55, .75), .42) * .35
        for k in EYE:
            c = c + (shade - c) * blob(EYE[k] + v3(0, -.12, -.20), .15) * .40
            c = c + (np.array(srgb('#d59a7c')) - c) * blob(EYE[k] + v3(0, -.15, .12), .15) * .35
        lz = np.min(np.stack([np.linalg.norm(P - (q + np.array([0, 0, -.035])), axis=1) for q in self.lip_pts]), 0)
        c = c + (lip - c) * (np.clip(1.25 - lz / .075, 0, 1) * .75)[:, None]
        jawm = np.clip((-.28 - P[:, 2]) / .35, 0, 1) * np.clip(-P[:, 1] + .1, 0, 1)
        c = c + (np.array(srgb('#b98f80')) - c) * (jawm * .28 * np.clip(.6 + .5 * n[:, 0], 0, 1))[:, None]      # a shaved jaw
        c = c + (np.array(srgb('#3a0e10')) - c) * self_in
        hm = np.clip((P[:, 1] - .16) / .10, 0, 1) * np.clip((.84 - P[:, 2]) / .06, 0, 1) * np.clip((P[:, 2] + .72) / .08, 0, 1) * np.clip((.74 - np.abs(P[:, 0])) / .06, 0, 1)      # scalp under the hair at the back
        c = c + (np.array(srgb('#a39887')) - c) * (hm * (.85 + .15 * n[:, 0]))[:, None]
        return np.clip(c, 0, 1)
