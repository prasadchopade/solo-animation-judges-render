# A hand with real finger joints, sculpted as one piece of clay. Right hand: +Y = fingers, +Z = back of the hand,
# the thumb is on -X. The palm is about 1 unit wide. A left hand is the mirror image.
import numpy as np
from . import sdf as S
from .sdf import F, v3, norm

FINGERS = ('index', 'middle', 'ring', 'little')


class Style:
    """One character's hands. Every character gets its own numbers: nobody shares a hand."""
    mcp = {'index': (-0.37, 0.50, 0.02), 'middle': (-0.125, 0.56, 0.055), 'ring': (0.125, 0.52, 0.04), 'little': (0.355, 0.42, -0.015)}
    length = {'index': (0.43, 0.27, 0.22), 'middle': (0.47, 0.30, 0.23), 'ring': (0.43, 0.28, 0.22), 'little': (0.34, 0.21, 0.19)}
    radius = {'index': (.132, .120, .108, .094), 'middle': (.136, .124, .111, .096), 'ring': (.130, .118, .106, .092), 'little': (.116, .104, .094, .082)}
    thumb_root = (-0.27, -0.30, -0.07)
    thumb_len = (0.42, 0.33, 0.26)
    thumb_rad = (.185, .150, .134, .108)
    heel_y = -0.47
    wrist = (.27, .245, -1.25, .74)      # radius at the hand, radius at the sleeve, y of the end, flattening
    plump = 1.0                          # how fat the pads are
    nails = True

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
P_CROSS = dict(index=(24, 22, 6, 2), middle=(-25, -4, 16, 8), ring=(5, 84, 102, 66), little=(9, 86, 100, 64), thumb=T_CROSS)
P_HEART = dict(index=(-8, 10, 14, 8), middle=(-1, 9, 16, 9), ring=(6, 12, 18, 10), little=(14, 14, 20, 12), thumb=(50, 18, 8, 8, (0.75, 0.4, -0.5)))
P_PINCH = dict(index=(-4, 50, 48, 22), middle=(2, 26, 34, 20), ring=(8, 20, 30, 18), little=(15, 16, 26, 16), thumb=(38, 58, 10, 10, (0.5, 0.75, -0.3)))
POSES = dict(rest=P_REST, open=P_OPEN, fist=P_FIST, point=P_POINT, up=P_UP, cross=P_CROSS, heart=P_HEART, pinch=P_PINCH)


def mixpose(a, b, t):
    out = {}
    for k in FINGERS:
        out[k] = tuple((1 - t) * x + t * y for x, y in zip(a[k], b[k]))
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
            ab, a1, a2, a3 = [np.radians(x) for x in pose[n]]
            side = np.array([np.cos(ab), -np.sin(ab), 0.0])       # the hinge axis (toward the little finger)
            fwd = np.array([np.sin(ab), np.cos(ab), 0.0])
            p = np.array(st.mcp[n], float); pts = [p]; ds = []
            ang = 0.0
            for a, L in zip((a1, a2, a3), st.length[n]):
                ang += a
                d = fwd * np.cos(ang) - np.array([0, 0, 1.0]) * np.sin(ang)
                ds.append(fwd * np.sin(ang) + np.array([0, 0, 1.0]) * np.cos(ang))
                p = p + d * L; pts.append(p)
            self.j[n] = pts; self.dors[n] = ds; _ = side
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
        palm = S.union(palm, S.ellip((0.285, -0.16, -0.085), (.150 * fat, .34, .155 * fat)), k=0.14)
        # the fleshy row under the fingers
        for a, b in (('index', 'middle'), ('middle', 'ring'), ('ring', 'little')):
            pa, pb = np.array(self.j[a][0]), np.array(self.j[b][0])
            palm = S.union(palm, S.cone(pa + (0.02, 0.02, -0.06), pb + (-0.02, 0.02, -0.06), .105, .105), k=0.10)
        palm = S.sub(palm, S.ellip((0.02, 0.02, -0.40), (.20, .30, .22)), k=0.16)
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
                bumps.append(S.sphere(pts[i] + dn * r[i] * 0.13, r[i] * 0.93))
            ch = S.union(ch, *bumps, k=0.07)
            # the soft pad of the fingertip
            dl = norm(pts[3] - pts[2]); dn = np.array(self.dors[n][2])
            pad = S.ellip(pts[3] - dl * 0.02 - dn * r[3] * 0.30, (r[3] * .86, r[3] * .80, r[3] * 1.15), S.frame(dl))
            ch = S.union(ch, pad, k=0.05)
            # flesh of the first two segments, palm side
            if n != 'thumb':
                for i in (0, 1):
                    c = (pts[i] * .45 + pts[i + 1] * .55) - np.array(self.dors[n][i]) * r[i] * 0.16
                    L = np.linalg.norm(pts[i + 1] - pts[i])
                    ch = S.union(ch, S.ellip(c, (r[i] * .88, r[i] * .88, L * .46), S.frame(pts[i + 1] - pts[i])), k=0.04)
            if st.nails:
                w = r[3] * (0.80 if n != 'thumb' else 0.86)
                zc = pts[3] + dn * r[3] * 0.80 + dl * r[3] * 0.18
                x = np.cross(dn, dl)
                R = np.stack([norm(x), norm(dl), norm(dn)], 1).astype(F)
                nail = S.ellip(zc - dn * r[3] * 0.16, (w, r[3] * 1.06, r[3] * 0.34), R)
                nails.append((nail, S.ellip(zc - dn * r[3] * 0.16, (w * 1.14, r[3] * 1.2, r[3] * .46), R)))
            chains.append(ch)
        base = palm
        for r, k in roots:
            base = S.union(base, r, k=k)
        # crisp creases where separate fingers touch each other or the palm
        body = S.union(base, *chains, k=0.016)
        if nails:
            for nail, groove in nails:
                body = S.union(S.sub(body, S.shell(groove, 0.012), k=0.012), nail, k=0.006)
        self.nails = [n for n, _ in nails]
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
