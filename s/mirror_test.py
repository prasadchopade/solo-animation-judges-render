# The clue: crossed fingers behind a back, seen in a mirror. Same framing as the hero shot, a stand-in body.
import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, bpy, math
from mathutils import Vector
from jl import bl, sdf as S, hand as H, mats as M, garment as G
A = bl.args(w=540, h=960, spp=48, name='mirror', hs=.40, curve=0.0, my=1.9, mx=1.18, mz=1.86, mr=.50, rot=0.0, up=52.0)
from s import hand_test_parts as HP
bl.reset()
twd = M.cloth('tweed', M.srgb('#5d4522'), M.srgb('#a9803f'), uvscale=34, kind='herringbone', fleck=M.srgb('#c9402a'), width=7)
trs = M.cloth('trs', M.srgb('#2d2a2c'), M.srgb('#4a4546'), uvscale=34, kind='twill')
shirt = M.cloth('shirt', M.srgb('#e9e4d8'), M.srgb('#d9d2c2'), uvscale=70, kind='plain', flecks=0)
skin = M.clay('skin', scale=2.6, sss=.28, rough=.5)
# stand-in body
body = S.union(S.ellip((0, -.06, 1.56), (.60, .52, .60)), S.ellip((0, -.10, 1.16), (.60, .56, .46)), k=.25)
tor = S.sub(S.grow(body, .05), S.halfspace((0, 0, 1), .84), k=.03)
bl.sculpt('torso', tor, (-.9, -.9, .7), (.9, .8, 2.3), .02, twd, uv=lambda P, N: np.stack([np.arctan2(P[:, 0], -P[:, 1]) * .62, P[:, 2]], 1),
          disp=lambda P, N: S.fbm(P * 2.5, 3, 2) * .02)
bl.sculpt('head', S.union(S.ellip((0, 0, 2.62), (.46, .48, .52)), S.sphere((0, -.5, 2.55), .15), k=.12), (-.8, -.9, 2), (.8, .8, 3.3), .025, skin, paint=lambda P, N: np.tile(M.srgb('#d9a27e'), (len(P), 1)))
for sx in (-1, 1):
    leg = G.Limb([(sx * .27, 0, .95), (sx * .27, .02, .5), (sx * .26, 0, .08)], [.22, .17, .15])
    bl.sculpt('leg', leg.f, (-.7, -.5, -.1), (.7, .5, 1.2), .025, trs, uv=leg.uv)
    sh = S.union(S.ellip((sx * .28, -.14, .08), (.15, .30, .12)), k=0)
    bl.sculpt('shoe', sh, (-.6, -.6, -.1), (.6, .3, .3), .02, M.plain('shoe', (.02, .008, .004), .15, coat=1))
hs = A['hs']
# his left arm (picture right): elbow out, wrist behind the back, hand up with crossed fingers
el = np.array([.90, .24, 1.12]); wr = np.array([.22, .80, 1.40])
La = G.Limb([(.56, .02, 1.84), (.80, .10, 1.52), tuple(el), tuple(el * .45 + wr * .55 + np.array([.02, .03, 0])), tuple(wr)], [.20, .20, .185, .165, .150])
er = np.array([-.90, .24, 1.12]); wl = np.array([-.10, .86, 1.22])
Ra = G.Limb([(-.56, .02, 1.84), (-.80, .10, 1.52), tuple(er), tuple(er * .45 + wl * .55), tuple(wl)], [.20, .20, .185, .165, .150])
for nm, L, e in (('armL', La, el), ('armR', Ra, er)):
    bl.sculpt(nm, L.f, (-1.3, -.4, .8), (1.3, 1.2, 2.2), .018, twd, uv=L.uv, disp=G.elbow_folds(L, L.L[-1] * .56, np.array([-np.sign(e[0]) * .6, .6, .2]), amp=.03, seed=3))
HP.put_hand('cross', skin, wr, up=A['up'], face=np.array([A['mx'], A['my'], A['mz']]) - wr, left=True, hs=hs, cuff=shirt, frm=wr - el, rot=A['rot'])
HP.put_hand('fist', skin, wl + np.array([.14, .02, .0]), up=8, face=(0.1, 1, 0), left=False, hs=hs, cuff=shirt, frm=wl - er, rot=0)
# room
bl.world((.05, .045, .07), .5)
V, Q = HP.curtain(y=3.6)
bl.make_mesh('curtain', V, Q, M.velvet('v', M.srgb('#3a0d12'), M.srgb('#a32a2a')))
flo = bl.bevel_box('floor', (14, 14, .2), M.wood('fl', scale=.8, axis='X'), .02, loc=(0, -2, -.1))
# the mirror: a round shaving mirror on a stand, bulbs round it
m = np.array([A['mx'], A['my'], A['mz']]); cam = np.array([0.0, -12.0, 2.0]); hnd = wr + np.array([-.08, .02, .22])
n = (cam - m) / np.linalg.norm(cam - m) + (hnd - m) / np.linalg.norm(hnd - m); n /= np.linalg.norm(n)
mir, mt = M.new('mirror'); M.out(mt, M.principled(mt, color=(.93, .93, .93), metal=1.0, rough=.012))
r = A['mr']; rc = A['curve']
rr = np.linspace(0, r, 40); prof = [(x, (x * x / (2 * rc) if rc else 0.0)) for x in rr]
gl = bl.lathe('glass', prof, mir, seg=128)
Rm = S.frame(n); from mathutils import Matrix
root = bl.empty('mroot', tuple(m)); root.rotation_euler = Matrix(Rm.tolist()).to_euler(); gl.parent = root
br = M.metal('brass', (.78, .52, .22), .22)
fr = bl.lathe('frame', [(r - .02, .015), (r + .00, .04), (r + .05, .05), (r + .09, .02), (r + .09, -.04), (r - .02, -.06)], br, seg=128); fr.parent = root
bulb = M.emit('bulb', bl.kelvin(2900), 26)
for i in range(14):
    a = 2 * np.pi * i / 14
    b = bl.lathe('b', [(0.001, .05), (.03, .04), (.045, 0), (.03, -.04), (.001, -.05)], bulb, seg=24); b.parent = root; b.location = ((r + .05) * np.cos(a), (r + .05) * np.sin(a), .08)
bl.tube_mesh('stand', [(m[0] + .1, m[1] + .12, 0), (m[0] + .1, m[1] + .12, m[2] - .1)], .04, br)
bl.light('SPOT', (-2.2, -5.5, 6.5), (0, 0, 1.5), 1500, bl.kelvin(3500), .35, spot=34)
bl.light('AREA', (-3.5, 2.4, 3.6), (0, 0, 1.6), 160, bl.kelvin(5200), 1.2)
bl.light('AREA', (3.2, 2.0, 3.4), (0, .3, 1.5), 150, (1, .42, .25), 1.0)
bl.light('AREA', (0, -9, 2), (0, 0, 1.4), 60, (.5, .65, 1), 3)
c = bl.camera(tuple(cam), (.21, 0, 1.44), 75)
for nm, p in (('wrist', wr), ('mirror', m)):
    bl.log(nm, bl.project(c, tuple(p), 1080, 1920))
bl.render(f"out/{A['name']}", A['w'], A['h'], A['spp'])
