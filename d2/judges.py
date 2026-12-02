# Direction 2's judges: four big vinyl toys with faces made of LED dots. Local: the face's centre at the origin, facing -Y.
import numpy as np, bpy, math
from mathutils import Matrix, Vector
from jl import bl, sdf as S, mats as M, garment as G, faces
from jl.sdf import srgb, v3
from d1.judges import rrect, panel, screen
from .toyman import vinyl


def mats():
    m = {}
    m['white'] = vinyl('w2', srgb('#f6f4ee'), .20, .7)
    m['cream'] = vinyl('c2', srgb('#efe3c8'), .24, .6)
    m['mint'] = vinyl('m2', srgb('#35d6a4'), .20, .7)
    m['yellow'] = vinyl('y2', srgb('#ffd028'), .22, .6)
    m['black'] = vinyl('k2', srgb('#0a0a0d'), .18, .9, 0)
    m['glass'] = M.glossblack('g2', (.004, .004, .006), .06)
    m['chrome'] = M.metal('ch2', (.88, .89, .90), .05, .04)
    m['gold'] = M.metal('go2', (1.0, .72, .25), .10, .05)
    m['blue'] = vinyl('b2', srgb('#2f7bff'), .16, .9)
    m['lilac'] = vinyl('l2', srgb('#a06bff'), .18, .8)
    m['red'] = vinyl('r2', srgb('#ff3b2e'), .20, .8)
    return m


def ledface(name, outline, img, y, parent, strength=3.6, dome=.0):
    return screen(name, outline, img, y, parent, strength, dome, rough=.05)


def clause(m, e='polite', amp=.15, strength=3.4, seed=1):
    """A page in white vinyl, one corner folded; a judge's wig of fat white balls."""
    root = bl.empty('clause2'); head = bl.empty('clause2h'); head.parent = root; w, h = .54, .70
    f = S.box((0, 0, 0), (w / 2, .105, h / 2), .060); f = S.sub(f, S.move(S.box((0, 0, 0), (.16, .3, .16), .01), (w / 2, 0, h / 2), S.euler(0, 45, 0)), k=.02)
    f = S.sub(f, S.box((0, -.11, -.01), (w / 2 - .055, .03, h / 2 - .075), .05), k=.015); o = bl.sculpt('c2_page', f, (-.4, -.25, -.5), (.4, .25, .5), .0085, m['white']); o.parent = head
    fold = S.inter(S.move(S.box((0, 0, 0), (.150, .030, .150), .014), (w / 2 - .104, -.085, h / 2 - .104), S.euler(0, 45, 0)), S.halfspace((-1, 0, -1), float(-(w / 2 - .104 + h / 2 - .104) / math.sqrt(2)) + .115), k=.01)
    o = bl.sculpt('c2_fold', fold, (0, -.2, 0), (.4, .1, .5), .007, m['cream']); o.parent = head
    out = rrect(w - .125, h - .165, .045) + [0, -.01]; panel('c2_gl', out * 1.02, .02, m['glass'], .004, head, -.080); ledface('clause2_face', out, faces.clause(e, amp, 'dots'), -.0925, head, strength)
    rng = np.random.default_rng(seed); balls = []
    for k in range(9):
        a = math.radians(-8 + 196 * k / 8); r = .098; balls.append(S.sphere((.315 * np.sign(math.cos(a)) * abs(math.cos(a)) ** .5, .02, .06 + .385 * max(math.sin(a), 0) ** .55), r))
    for s in (-1, 1):
        for i in range(4): balls.append(S.sphere((s * (.330 + .012 * i), .02, -.04 - .135 * i), .098 + .008 * i))
    for k in range(5): balls.append(S.sphere((-.22 + .11 * k, .13, .42 - .02 * abs(k - 2)), .095))
    for k in range(3):
        for j in range(4): balls.append(S.sphere((-.20 + .20 * k, .17, .28 - .16 * j), .105))
    o = bl.sculpt('c2_wig', S.union(*balls, k=.018), (-.6, -.3, -.7), (.6, .4, .7), .010, m['white']); o.parent = head
    tk = bl.empty('t', (0, -.10, -.445)); tk.parent = head; panel('c2_tick', rrect(.44, .075, .03), .04, m['glass'], .010, tk); ledface('c2_tickf', rrect(.41, .056, .02), faces.ticker(), -.0215, tk, 2.6)
    o = bl.lathe('c2_body', [(.001, -.44), (.16, -.46), (.22, -.56), (.30, -.80), (.40, -1.15), (.42, -1.25), (.38, -1.29), (.001, -1.29)][::-1], m['white'], seg=96); o.parent = root
    return root, head


def chatty(m, e='hype', amp=.15, strength=3.4, tail=1):
    root = bl.empty('chatty2'); head = bl.empty('chatty2h'); head.parent = root; w, h = .68, .52
    f = S.box((0, 0, 0), (w / 2, .15, h / 2), .145); tl = S.tube([(tail * .12, .0, -.18), (tail * .20, .0, -.30), (tail * .30, .0, -.40), (tail * .345, .0, -.415)], [.115, .085, .050, .024], k=.02); f = S.union(f, tl, k=.06)
    f = S.sub(f, S.box((0, -.15, 0), (w / 2 - .075, .035, h / 2 - .075), .035), k=.02); o = bl.sculpt('b2_shell', f, (-.5, -.3, -.55), (.5, .3, .4), .009, m['mint']); o.parent = head
    out = rrect(w - .165, h - .165, .13); panel('b2_gl', out * 1.02, .02, m['glass'], .004, head, -.118); ledface('chatty2_face', out, faces.chatty(e, amp, 'dots'), -.1305, head, strength)
    th = np.radians(np.linspace(0, 180, 44)); b = bl.tube_mesh('b2_band', [(.405 * np.cos(a), .0, .03 + .40 * np.sin(a)) for a in th], .036, m['yellow'], seg=20, squash=1.5); b.parent = head
    for s in (-1, 1):
        o = bl.lathe('b2_cup', [(.001, .13), (.085, .13), (.125, .10), (.135, .05), (.125, .0), (.001, -.01)][::-1], m['yellow'], seg=64, loc=(s * .325, .0, .0)); o.rotation_euler = (0, math.radians(90 * s), 0); o.parent = head
        o = bl.lathe('b2_cup2', [(.001, .155), (.055, .152), (.070, .135), (.072, .12), (.001, .12)][::-1], m['black'], seg=64, loc=(s * .325, .0, .0)); o.rotation_euler = (0, math.radians(90 * s), 0); o.parent = head
    bs = -tail; b = bl.tube_mesh('b2_boom', S.catmull([(bs * .43, -.02, -.02), (bs * .44, -.18, -.16), (bs * .34, -.27, -.27), (bs * .19, -.29, -.29)], 12), .020, m['black'], seg=14); b.parent = head
    o = bl.sculpt('b2_mic', S.ellip((bs * .16, -.29, -.29), (.075, .06, .06)), (-.4, -.4, -.45), (.4, -.15, -.15), .008, m['red']); o.parent = head
    o = bl.lathe('b2_body', [(.001, -.36), (.10, -.38), (.22, -.46), (.31, -.66), (.33, -.95), (.28, -1.18), (.20, -1.25), (.001, -1.25)][::-1], m['mint'], seg=96); o.parent = root
    return root, head


def grock(m, e='roast', amp=.2, strength=3.8):
    root = bl.empty('grock2'); head = bl.empty('grock2h'); head.parent = root; a = .60
    f = S.box((0, 0, 0), (a / 2, a / 2, a / 2), .075); f = S.sub(f, S.box((0, -a / 2, 0), (a / 2 - .055, .03, a / 2 - .055), .05), k=.015); o = bl.sculpt('g2_cube', f, (-.4, -.4, -.4), (.4, .4, .4), .0095, m['black']); o.parent = head
    out = rrect(a - .125, a - .125, .055); panel('g2_gl', out * 1.02, .02, m['glass'], .004, head, -a / 2 + .038); ledface('grock2_face', out, faces.grock(e, amp, 'dots'), -a / 2 + .0255, head, strength)
    rng = np.random.default_rng(11); hit = np.array([.140, -.160]); gm = M.plain('g2_crack', (.65, .68, .72), .06, coat=1.0)
    for i in range(8):
        an = i / 8 * 2 * np.pi + rng.normal() * .25; p = hit.copy(); pts = [p.copy()]; L = rng.uniform(.10, .30)
        for k in range(5): p = np.clip(p + np.array([np.cos(an), np.sin(an)]) * L / 5, -.23, .23); an += rng.normal() * .35; pts.append(p.copy())
        q = bl.tube_mesh('crk', [(x, -a / 2 + .0225, z) for x, z in pts], np.linspace(.0036, .0012, 6), gm, seg=6); q.parent = head
    for k in range(5):                                                    # a mohawk of chrome spikes
        y = -.20 + .10 * k; o = bl.lathe('g2_spike', [(.052, .0), (.050, .012), (.004, .20 + .03 * (k in (1, 2, 3))), (.001, .205 + .03 * (k in (1, 2, 3)))], m['chrome'], seg=40, loc=(0, y, a / 2 - .004)); o.parent = head
    body = S.union(S.ellip((0, .02, -.66), (.42, .26, .24)), S.ellip((0, .02, -.98), (.34, .25, .32)), k=.16); o = bl.sculpt('g2_body', S.inter(body, S.halfspace((0, 0, -1), 1.25), k=.04), (-.6, -.4, -1.4), (.6, .5, -.3), .014, m['black']); o.parent = root
    for k in range(13):                                                   # a spiked collar
        t = 2 * np.pi * k / 13; n = np.array([np.cos(t), np.sin(t) * .8, .35]); n /= np.linalg.norm(n); o = bl.lathe('g2_cs', [(.040, 0), (.004, .13), (.001, .133)], m['chrome'], seg=24); o.rotation_euler = Matrix(S.frame(n).tolist()).to_euler(); o.location = (.275 * np.cos(t), .02 + .205 * np.sin(t), -.455); o.parent = root
    for k in range(26):                                                   # a gold chain
        t = np.pi * (1.06 + .88 * k / 25); p = np.array([.27 * np.cos(t), -.235 - .03 * np.sin(np.pi * k / 25), -.53 + .24 * np.sin(t)]); o = bl.sculpt('g2_link', S.sphere((0, 0, 0), .030), (-.04,) * 3, (.04,) * 3, .006, m['gold']) if False else None
    return root, head


def gemmini(m, eg='wow', em='doubt', amp=.15, strength=3.4):
    root = bl.empty('gemmini2'); hg = bl.empty('gem2', (.150, .0, .26)); hm = bl.empty('mini2', (-.235, .0, .0)); hg.parent = root; hm.parent = root
    oc = np.array([(.255 * np.cos(a), .265 * np.sin(a)) for a in np.radians(np.arange(22.5, 382, 45))]); V, Q = [], []; rings = [(.74, -.125), (.79, -.132), (1.0, -.050), (1.04, .02), (.92, .12), (.55, .20)]
    for sc, y in rings: V.append(np.stack([oc[:, 0] * sc, np.full(8, y), oc[:, 1] * sc], 1))
    for i in range(len(rings) - 1):
        a = i * 8 + np.arange(8); b = i * 8 + (np.arange(8) + 1) % 8; Q.append(np.stack([a, b, b + 8, a + 8], 1))
    c0 = len(rings) * 8; V.append(np.array([[0, .23, 0]])); a = (len(rings) - 1) * 8 + np.arange(8); b = (len(rings) - 1) * 8 + (np.arange(8) + 1) % 8; Q.append(np.stack([a, b, np.full(8, c0), np.full(8, c0)], 1))
    o = bl.make_mesh('gem2_shell', np.concatenate(V), np.concatenate(Q), m['blue'], smooth=False); md = o.modifiers.new('b', 'BEVEL'); md.width = .014; md.segments = 3; o.parent = hg
    g2 = np.vstack([oc[i] + (oc[(i + 1) % 8] - oc[i]) * f for i in range(8) for f in np.linspace(0, 1, 8, endpoint=False)]).reshape(-1, 2) * .73; ledface('gem2_face', g2, faces.gem(eg, amp, 'dots'), -.1265, hg, strength)
    o = bl.lathe('mini2_shell', [(.145, .098), (.165, .104), (.196, .075), (.205, .01), (.185, -.085), (.120, -.160), (.001, -.185)][::-1], m['lilac'], seg=80); o.rotation_euler = (math.radians(90), 0, 0); o.parent = hm
    ci = np.array([(.145 * np.cos(a), .145 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 72, endpoint=False)]); ledface('mini2_face', ci, faces.mini(em, amp, 'dots'), -.097, hm, strength, .004)
    for s, x, top, mt in ((1, .15, .10, 'blue'), (-1, -.235, -.14, 'lilac')):
        o = bl.sculpt('gm2_neck', S.tube([(s * .12, .02, -.50), (x, .03, (top - .45) / 2), (x, .03, top)], [.10, .075, .07], k=.02), (-.5, -.2, -.7), (.5, .25, .2), .010, m[mt]); o.parent = root
        o = bl.sculpt('gm2_body', S.inter(S.union(S.ellip((s * .17, .02, -.72), (.23, .24, .28)), S.ellip((s * .15, .02, -1.0), (.20, .23, .28)), k=.12), S.halfspace((-s, 0, 0), 0.004), k=.02), (-.6, -.4, -1.4), (.6, .4, -.3), .012, m[mt]); o.parent = root
    return root, (hg, hm)
