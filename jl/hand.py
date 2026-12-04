# A hand with real finger joints, sculpted as one piece of clay. Right hand: +Y = fingers, +Z = back of the hand,
# the thumb is on -X. The palm is about 1 unit wide. A left hand is the mirror image.
import numpy as np
from . import sdf as S
from .sdf import F, v3, norm

FINGERS = ('index', 'middle', 'ring', 'little')


class Style:
    """One character's hands. Every character gets its own numbers: nobody shares a hand."""
    mcp = {'index': (-0.37, 0.50, 0.02), 'middle': (-0.125, 0.56, 0.055), 'ring': (0.125, 0.52, 0.04), 'little': (0.355, 0.42, -0.015)}
    length = {'index': (0.47, 0.31, 0.25), 'middle': (0.52, 0.34, 0.26), 'ring': (0.47, 0.32, 0.25), 'little': (0.37, 0.24, 0.21)}
    radius = {'index': (.132, .120, .108, .094), 'middle': (.136, .124, .111, .096), 'ring': (.130, .118, .106, .092), 'little': (.116, .104, .094, .082)}
    thumb_root = (-0.26, -0.20, -0.07)
    thumb_len = (0.42, 0.33, 0.26)
    thumb_rad = (.185, .150, .134, .108)
    heel_y = -0.36
    wrist = (.265, .24, -1.25, .74)      # radius at the hand, radius at the sleeve, y of the end, flattening
    plump = 1.0                          # how fat the pads are
    nails = True
    knuckle = 1.0                        # how much the joints stand out
    crease = 1.0
    flesh = 1.0                          # how much each phalanx swells on the palm side
    cushion = True                       # flesh under folded fingers, so a fist isn't hollow
    lines = True

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


# a pose: per finger (spread toward the little finger, MCP, PIP, DIP) in degrees; curl is toward the palm
# the thumb: (azimuth from +Y toward -X, elevation toward the palm, MCP bend, IP bend, bend-toward vector)
P_REST = dict(index=(-6, 22, 26, 14), middle=(-1, 26, 32, 18), ring=(4, 30, 38, 20), little=(9, 32, 40, 22), thumb=(48, 30, 14, 16, (0.75, 0.35, -0.55)))
P_OPEN = dict(index=(-13, 2, 6, 3), middle=(-2, 0, 5, 3), ring=(8, 3, 8, 4), little=(20, 6, 10, 6), thumb=(62, 16, 6, 2, (0.75, 0.4, -0.5)))
T_FIST = ((-.40, .10, -.36), (-.20, .22, -.62), (.055, .275, -.635))
T_CROSS = ((-.39, .06, -.37), (-.17, .20, -.62), (.085, .265, -.625))
T_POINT = ((-.40, .08, -.35), (-.19, .20, -.60), (.05, .26, -.63))
P_FIST = dict(index=(-2, 80, 100, 66), middle=(0, 82, 102, 66), ring=(2, 84, 102, 66), little=(5, 86, 100, 64), thumb=T_FIST)
P_POINT = dict(index=(-4, 4, 8, 5), middle=(0, 80, 100, 64), ring=(2, 83, 102, 66), little=(5, 85, 100, 64), thumb=T_POINT)
P_UP = dict(index=(-2, 80, 98, 60), middle=(0, 82, 100, 62), ring=(2, 83, 100, 62), little=(5, 84, 98, 60), thumb=(74, -4, -8, -14, (0.75, 0.4, -0.5)))
P_CROSS = dict(index=(11.5, 20, 4, 2, 15), middle=(-12.5, -6, 18, 8, -17), ring=(5, 84, 102, 66), little=(9, 86, 100, 64), thumb=T_CROSS)
P_HEART = dict(index=(-8, 10, 14, 8), middle=(-1, 9, 16, 9), ring=(6, 12, 18, 10), little=(14, 14, 20, 12), thumb=(50, 18, 8, 8, (0.75, 0.4, -0.5)))
P_PINCH = dict(index=(0, 46, 56, 34), middle=(3, 24, 32, 20), ring=(9, 16, 28, 18), little=(17, 10, 24, 16), thumb='index')
P_OATH = dict(index=(-2, 2, 5, 3), middle=(0, 0, 4, 2), ring=(1.5, 2, 6, 3), little=(5, 5, 8, 5), thumb=(34, 16, 8, 4, (0.75, 0.4, -0.5)))
P_GRIP = dict(index=(-3, 42, 58, 34), middle=(0, 46, 60, 36), ring=(3, 48, 62, 36), little=(7, 50, 60, 36), thumb=(40, 50, 18, 22, (0.6, 0.6, -0.5)))
P_OATH_O = dict(index=(-7, 2, 5, 3), middle=(-1.5, 0, 4, 2), ring=(4.5, 2, 6, 3), little=(11, 5, 8, 5), thumb=(42, 16, 8, 4, (0.75, 0.4, -0.5)))
POSES = dict(oath_o=P_OATH_O, oath=P_OATH, grip=P_GRIP, rest=P_REST, open=P_OPEN, fist=P_FIST, point=P_POINT, up=P_UP, cross=P_CROSS, heart=P_HEART, pinch=P_PINCH)


def mixpose(a, b, t):
    out = {}
    for k in FINGERS:
        out[k] = tuple((1 - t) * x + t * y for x, y in zip(a[k][:4], b[k][:4]))
    ta, tb = a['thumb'], b['thumb']
    if np.ndim(ta[0]) or np.ndim(tb[0]):
        out['thumb'] = ta if t < .5 else tb
        return out
    out['thumb'] = tuple((1 - t) * x + t * y for x, y in zip(ta[:4], tb[:4])) + (tuple((1 - t) * x + t * y for x, y in zip(ta[4], tb[4])),)
    return out


class Hand:
    def __init__(self, pose, style=None):
        self.st = st = style or Style()
        pose = POSES[pose] if isinstance(pose, str) else pose
        self.j = {}                                   # joints per finger: 4 points
        self.dors = {}                                # the dorsal direction per phalanx
        for n in FINGERS:
            ab, a1, a2, a3 = [np.radians(x) for x in pose[n][:4]]; xb = np.radians(pose[n][4]) if len(pose[n]) > 4 else 0.0
            side = np.array([np.cos(ab), -np.sin(ab), 0.0])       # the hinge axis (toward the little finger)
            fwd = np.array([np.sin(ab), np.cos(ab), 0.0])
            p = np.array(st.mcp[n], float); pts = [p]; ds = []
            ang = 0.0
            for i_, (a, L) in enumerate(zip((a1, a2, a3), st.length[n])):
                ang += a
                if i_ >= 1 and xb:                        # the finger also leans sideways from its middle joint (crossed fingers)
                    k_ = ab + xb * (1.0 if i_ == 1 else 1.15); fwd = np.array([np.sin(k_), np.cos(k_), 0.0])
                d = fwd * np.cos(ang) - np.array([0, 0, 1.0]) * np.sin(ang)
                ds.append(fwd * np.sin(ang) + np.array([0, 0, 1.0]) * np.cos(ang))
                p = p + d * L; pts.append(p)
            self.j[n] = pts; self.dors[n] = ds; _ = side
        if isinstance(pose['thumb'], str):              # the thumb's tip meets that finger's tip
            q = self.j[pose['thumb']]; tipd = np.array(q[3]) - np.array(q[2]); tipd /= np.linalg.norm(tipd)
            r0 = np.array(st.thumb_root, float); t = np.array(q[3]) - np.array(self.dors[pose['thumb']][2]) * (st.radius[pose['thumb']][3] + st.thumb_rad[3]) * .92 - tipd * .02
            c = S.bez(r0, (r0 + t) / 2 + np.array([-.30, .06, -.16]), t, n=60); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]); tot = sum(st.thumb_len)
            pose = dict(pose); pose['thumb'] = tuple(tuple(np.array([np.interp(L[-1] * f, L, c[:, k]) for k in range(3)])) for f in (st.thumb_len[0] / tot, (st.thumb_len[0] + st.thumb_len[1]) / tot, 1.0))
        if np.ndim(pose['thumb'][0]):                  # the thumb's three joints given outright (closed poses)
            pts = [np.array(st.thumb_root, float)] + [np.array(q, float) for q in pose['thumb']]
            ds = []
            for i in range(3):
                d = pts[i + 1] - pts[i]; d /= np.linalg.norm(d)
                hint = np.array([-0.55, -0.1, -0.85]) if i else np.array([-0.8, 0.3, 0.2])
                o = hint - (hint @ d) * d; ds.append(o / np.linalg.norm(o))
            self.j['thumb'] = pts; self.dors['thumb'] = ds
            self._build(); return
        az, el, b1, b2, tv = pose['thumb']
        az, el = np.radians(az), np.radians(el)
        d = np.array([-np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), -np.sin(el)])
        tv = np.array(tv, float); p = np.array(st.thumb_root, float); pts = [p]; ds = []
        ang = 0.0
        t = tv - (tv @ d) * d; t /= np.linalg.norm(t)
        for b, L in zip((0, b1, b2), st.thumb_len):
            ang += np.radians(b)
            dd = d * np.cos(ang) + t * np.sin(ang)
            ds.append(-(t * np.cos(ang) - d * np.sin(ang)))
            p = p + dd * L; pts.append(p)
        self.j['thumb'] = pts; self.dors['thumb'] = ds
        self._build()

    # ----------------------------------------------------------------
    def _build(self):
        st = self.st; fat = st.plump
        roots, chains, nails, pads = [], [], [], []
        heel = {'index': (-0.19, st.heel_y + .05, 0.0), 'middle': (-0.065, st.heel_y, 0.03), 'ring': (0.065, st.heel_y, 0.02), 'little': (0.19, st.heel_y + .05, -0.02)}
        slab = []
        for n in FINGERS:
            slab.append(S.cone(heel[n], self.j[n][0], .150, st.radius[n][0] * 1.10))
        palm = S.union(*slab, k=0.17)
        th = self.j['thumb']
        mid = (np.array(th[0]) * .42 + np.array(th[1]) * .58)
        ax = S.frame(np.array(th[1]) - np.array(th[0]))
        palm = S.union(palm, S.ellip(mid, (.185 * fat, .165 * fat, .30), ax), k=0.15)
        palm = S.union(palm, S.ellip((0.285, -0.10, -0.085), (.150 * fat, .30, .155 * fat)), k=0.14)
        # the fleshy row under the fingers
        for a, b in (('index', 'middle'), ('middle', 'ring'), ('ring', 'little')):
            pa, pb = np.array(self.j[a][0]), np.array(self.j[b][0])
            palm = S.union(palm, S.cone(pa + (0.02, 0.02, -0.06), pb + (-0.02, 0.02, -0.06), .105, .105), k=0.10)
            if np.linalg.norm(pa - pb) > .34:                # knuckles set wide apart: flesh between them, no pinhole
                palm = S.union(palm, S.cone(pa + (.06, -.10, 0), pb + (0, -.10, 0), .125, .145), S.cone(pa + (.03, -.02, 0), pb + (0, -.02, 0), .100, .105), k=0.10)
        palm = S.sub(palm, S.ellip((0.02, 0.06, -0.40), (.20, .27, .22)), k=0.16)
        folded = [n for n in FINGERS if np.array(self.j[n][3])[1] < np.array(self.j[n][0])[1] + .05]
        if st.cushion and len(folded) >= 2:
            xs = [self.j[n][0][0] for n in folded]; palm = S.union(palm, S.ellip((float(np.mean(xs)) - .04, .12, -.19), (.17 + .30 * (max(xs) - min(xs)), .25, .17)), S.ellip((-.14, .02, -.22), (.20, .19, .15)), k=0.14)
        wr, we, wy, flat = st.wrist
        wrist = S.scale3(S.cone((0, st.heel_y + 0.02, 0), (0, wy, 0), wr, we), (1, 1, flat))
        palm = S.union(palm, wrist, k=0.20)
        for n in FINGERS + ('thumb',):
            pts = [np.array(p) for p in self.j[n]]
            r = st.radius[n] if n != 'thumb' else st.thumb_rad
            d0 = norm(pts[1] - pts[0])
            roots.append((S.cone(pts[0] - d0 * 0.10, pts[0] + d0 * np.linalg.norm(pts[1] - pts[0]) * 0.60, r[0] * 1.0, r[0] * .62 + r[1] * .38), 0.11 if n != 'thumb' else 0.16))
            ch = S.union(*[S.cone(pts[i], pts[i + 1], r[i], r[i + 1]) for i in range(3)], k=0.02)
            # joints: a little wider, and a soft knuckle on the back
            bumps = []
            for i in (1, 2):
                dn = np.array(self.dors[n][min(i, 2)]) + np.array(self.dors[n][i - 1]); dn /= np.linalg.norm(dn)
                bumps.append(S.sphere(pts[i] + dn * r[i] * 0.13 * st.knuckle, r[i] * (0.93 if st.knuckle > .6 else .86)))
            ch = S.union(ch, *bumps, k=0.07)
            # the soft pad of the fingertip
            dl = norm(pts[3] - pts[2]); dn = np.array(self.dors[n][2])
            pad = S.ellip(pts[3] - dl * 0.02 - dn * r[3] * 0.30, (r[3] * .86, r[3] * .80, r[3] * 1.15), S.frame(dl))
            ch = S.union(ch, pad, k=0.05)
            # flesh of the first two segments, palm side
            if n != 'thumb':
                for i in (0, 1):
                    c = (pts[i] * .45 + pts[i + 1] * .55) - np.array(self.dors[n][i]) * r[i] * 0.16 * st.flesh
                    L = np.linalg.norm(pts[i + 1] - pts[i])
                    ch = S.union(ch, S.ellip(c, (r[i] * .88, r[i] * .88, L * .46), S.frame(pts[i + 1] - pts[i])), k=0.04)
            if getattr(st, 'creases', False):                    # the skin folds at each joint, on the palm side
                for i in (1, 2):
                    a0, a1 = norm(pts[i] - pts[i - 1]), norm(pts[i + 1] - pts[i]); ax_ = norm(a0 + a1); dn_ = np.array(self.dors[n][i - 1]) + np.array(self.dors[n][min(i, 2)]); dn_ = norm(dn_ - (dn_ @ ax_) * ax_); sd_ = np.cross(ax_, dn_)
                    arc = [pts[i] + r[i] * 1.03 * (-np.cos(t_) * dn_ + np.sin(t_) * sd_) + ax_ * (.018 * np.cos(2 * t_)) for t_ in np.radians(np.linspace(-72, 72, 18))]
                    ch = S.sub(ch, S.tube(np.array(arc), .0095), k=.026)
            if st.nails:
                w = r[3] * (0.80 if n != 'thumb' else 0.86)
                zc = pts[3] + dn * r[3] * 0.80 + dl * r[3] * 0.18
                x = np.cross(dn, dl)
                R = np.stack([norm(x), norm(dl), norm(dn)], 1).astype(F)
                nail = S.ellip(zc - dn * r[3] * 0.10, (w * .92, r[3] * 1.02, r[3] * 0.26), R)
                nails.append((nail, zc))
            chains.append(ch)
        base = palm
        if getattr(st, 'lines', False):                     # the three lines of the palm
            lo = self.j['index'][0][1]
            for pts in ([(.40, .62, 0), (.10, .70, 0), (-.20, .88, 0)], [(.36, .28, 0), (0, .40, 0), (-.36, .48, 0)], [(-.30, .50, 0), (-.07, .18, 0), (-.10, -.34, 0)]):
                c = S.catmull([(x, y * lo, 0) for x, y, _ in pts], 8); z = np.full(len(c), -.62)
                for _ in range(40):
                    P_ = np.stack([c[:, 0], c[:, 1], z], 1).astype(F); z = z + np.clip(palm(P_), -.05, .2) * .8
                base = S.sub(base, S.tube(np.stack([c[:, 0], c[:, 1], z], 1), .012), k=.030)
        for r, k in roots:
            base = S.union(base, r, k=k)
        # crisp creases where separate fingers touch each other or the palm
        body = S.union(base, *chains, k=0.016)
        self.nails = [n for n, _ in nails]; self.nail_c = [c for _, c in nails]
        self.f = body

    def paint_masks(self, P):
        """0..1 masks for colour: warm knuckles and tips, pale nails."""
        tips = np.zeros(len(P), F); knuck = np.zeros(len(P), F); nail = np.zeros(len(P), F)
        for n in FINGERS + ('thumb',):
            p = [v3(*q) for q in self.j[n]]
            tips = np.maximum(tips, np.exp(-(S._len(P - p[3]) / 0.15) ** 2))
            for i in (0, 1, 2):
                dn = v3(*self.dors[n][min(i, 2)])
                knuck = np.maximum(knuck, np.exp(-(S._len(P - (p[i] + dn * 0.10)) / 0.13) ** 2) * (0.9 if i else 0.7))
        for f in self.nails:
            nail = np.maximum(nail, np.clip(-f(P) / 0.02 + 0.5, 0, 1))
        return tips, knuck, nail
