# THE FRIDAY ROBBER: her moves, as pure functions of the picture number (fixed numbers, no randomness), for the animatic keys and the
# film. frame 0's staging; the giggle (P2, shot A); the poses that are new in P3: sitting in her dent on the steps, handing him his mug,
# bending to set it down. Everything here is in her body's frame (x her left, -y her front, z up), as gran_body.build expects.
import math
import numpy as np
from jl import hand as H
from d1 import gran_head as GH, gran_body as GB

FRAME0 = dict(lens=40.0, bag=.95, ban=1.15, bx=.60, by=1.018, bz=-.30, hx=-.40, hy=-1.05, yaw=82.0, cx=.02, cy=-4.8, cz=2.05, tx=.06, tz=1.40, glove=.72, bell=.40,
              reach=.44, rise=.18, strap=1.0, rest=.093, hook_at=.60, mug_lean=10.0, foot=14.0, fstop=6.3)


def unit(v):
    v = np.asarray(v, float); return v / np.linalg.norm(v)


def Reul(d):
    x, y, z = np.radians(d)
    Rx = np.array([[1, 0, 0], [0, math.cos(x), -math.sin(x)], [0, math.sin(x), math.cos(x)]]); Ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    Rz = np.array([[math.cos(z), -math.sin(z), 0], [math.sin(z), math.cos(z), 0], [0, 0, 1]]); return Rz @ Ry @ Rx


def ik(sh, wr, pole, l1, l2):
    """Two-bone arm: shoulder, wrist, the side the elbow goes to."""
    sh, wr = np.asarray(sh, float), np.asarray(wr, float); d = wr - sh; L = min(np.linalg.norm(d), l1 + l2 - 1e-4); dn = d / np.linalg.norm(d)
    a = (l1 ** 2 - l2 ** 2 + L ** 2) / (2 * L); h = math.sqrt(max(l1 ** 2 - a ** 2, 0)); p = np.asarray(pole, float); p = p - (p @ dn) * dn; p /= np.linalg.norm(p)
    return sh + dn * a + p * h, sh + dn * L


def gun_arm(reach, rise, yaw, out=.10, l1=.27, l2=.30):
    """Frame 0's banana arm: the fist reach along the screen's x and rise above her shoulder; the elbow down and out."""
    sh = np.array([.29, .045, 1.005]); y_ = math.radians(yaw); side = np.array([math.cos(y_), -math.sin(y_), 0.0])
    wr = sh + side * reach + np.array([0, 0, rise]); d = wr - sh; L = np.linalg.norm(d); L = min(L, l1 + l2 - .011)
    a = (l1 ** 2 - l2 ** 2 + L ** 2) / (2 * L); h = math.sqrt(max(l1 ** 2 - a ** 2, 0)); dn = d / np.linalg.norm(d)
    pole = np.array([out, .10, -1.0]); pole = pole - (pole @ dn) * dn; pole /= np.linalg.norm(pole)
    return tuple(sh + dn * a + pole * h), tuple(sh + dn * L), tuple(side)


def hblend(a, b, e):
    """Two hand poses blended (finger angles, the thumb's direction)."""
    a = H.POSES[a] if isinstance(a, str) else a; b = H.POSES[b] if isinstance(b, str) else b; out = {}
    for f_ in a:
        va, vb = a[f_], b[f_]
        if isinstance(va, str) or isinstance(vb, str): out[f_] = vb if e > .5 else va; continue
        t_ = []
        for x, y in zip(va, vb):
            if isinstance(x, (tuple, list)): t_.append(tuple(unit(np.array(x) + (np.array(y) - np.array(x)) * e)))
            else: t_.append(x + (y - x) * e)
        out[f_] = tuple(t_)
    return out


def face_blend(a, b, e, **over):
    """Two faces blended; the eyes turn to crescents when the lids are nearly shut."""
    A_, B_ = GH.expr(a) if isinstance(a, str) else a, GH.expr(b) if isinstance(b, str) else b; E = {}
    for k_, v in A_.items():
        g = B_.get(k_, v)
        if isinstance(v, (tuple, list)): E[k_] = tuple(x + (y - x) * e for x, y in zip(v, g))
        elif isinstance(v, (int, float)) and not isinstance(v, bool): E[k_] = v + (g - v) * e
        else: E[k_] = v
    E.update(over); return E


# ---------------------------------------------------------------- the giggle (P2, shot A): her bag hand from her chest to her lips
T7 = 7 / 15.0


def ease(t, T=T7):
    u = min(max(t / T, 0.0), 1.0); return u * u * (3 - 2 * u)


HR0 = np.array(GH.POSE['robber'], float) + [0, 0, -24.0 - (FRAME0['yaw'] - 55.0)]; HR7 = HR0 + np.array([12.0, 4.0, 4.0]); SINK = -.015
NECK, HEAD_AT, HSC = np.array(GB.NECK, float), np.array(GB.HEAD_AT, float), GB.HSC
MOUTH_H = np.array([0, -.83, -.40])


def mouth(hr, sink=0.0):
    return NECK + np.array([0, 0, sink]) + Reul(hr) @ (HEAD_AT + HSC * MOUTH_H)


HR_G = np.array(GH.POSE['giggle'], float); WR_G = np.array([-.10, -.54, .89]); FY_G = np.array([.35, -.40, .80]); FC_G = np.array([.05, 1, .10])
SH_R = np.array([-.290, .045, 1.005]); SH_L = np.array([.290, .045, 1.005])
EL0 = np.array([-.430, .08, .775]); WR0 = np.array([-.470, -.16, .920]); FY0 = np.array([-.05, -1, .25]); FC0 = np.array([.6, 0, -.8])
L1, L2 = np.linalg.norm(EL0 - SH_R), np.linalg.norm(WR0 - EL0)


def giggle(k):
    """P2's giggle, picture k of 8 (on twos): everything gran_body.build needs for it."""
    t = k / 15.0; e = ease(t)
    RREL = Reul(HR7) @ Reul(HR_G).T; WR7 = mouth(HR7, SINK) + RREL @ (WR_G - mouth(HR_G)); FY7 = RREL @ FY_G; FC7 = RREL @ FC_G
    d0 = (WR0 - SH_R) / np.linalg.norm(WR0 - SH_R); P0 = (EL0 - SH_R) - ((EL0 - SH_R) @ d0) * d0; P7 = unit([-.4, .2, -1.0])
    wr = WR0 + (WR7 - WR0) * e + np.array([0, -.05, .02]) * math.sin(math.pi * e)
    el, wr = ik(SH_R, wr, unit(unit(P0) * (1 - e) + P7 * e), L1, L2)
    E = face_blend('robber', 'giggle', e, squeeze=1 if e >= .85 else 0, teeth=1 if e < .5 else 0, teethw=GH.expr('robber').get('teethw', 1.0))
    return dict(t=t, e=e, E=E, headrot=tuple(HR0 + (HR7 - HR0) * e), neck_off=(0.0, 0.0, SINK * e), hook_at=FRAME0['hook_at'] * (1 - e),
                bag_swing=7.0 * math.sin(math.pi * e),
                arms={'r': (tuple(el), tuple(wr), H.POSES['rest'] if e == 0 else hblend('rest', 'heart', e), tuple(unit(FY0 + (FY7 - FY0) * e)), tuple(unit(FC0 + (FC7 - FC0) * e)))})


def frame0_kwargs(p, detail=1.0, fur=1.0):
    """gran_body.build's arguments for frame 0's set-up at a giggle picture p (giggle(k))."""
    el_, wr_, aim_ = gun_arm(FRAME0['reach'], FRAME0['rise'], FRAME0['yaw'])
    return dict(mask='bandit', detail=detail, fur=fur, headrot=p['headrot'], bag_sc=FRAME0['bag'], bag_yaw=-FRAME0['yaw'], ban_sc=FRAME0['ban'], strap=FRAME0['strap'],
                rest=FRAME0['rest'], hook_at=p['hook_at'], mug_lean=FRAME0['mug_lean'], gun=dict(el=el_, wr=wr_, aim=aim_, back=(0, 0, 1.0)), arms=p['arms'],
                neck_off=p['neck_off'], bag_swing=p['bag_swing'])
