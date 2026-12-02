# The clue at hero framing with the real contestant: a round shaving mirror with bulbs, turned so it shows his back.
import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, bpy, math
from mathutils import Matrix
from jl import bl, sdf as S, mats as M
from d1 import frank, frank_head as FH, frank_body as FB
from s import hand_test_parts as HP
A = bl.args(w=1080, h=1920, spp=112, name='mirror2', my=1.75, mx=1.40, mz=2.05, mr=.58, curve=0.0, detail=1.0, fur=1.0, crop=0, e='smug')
bl.reset(); V3 = np.array
m = V3([A['mx'], A['my'], A['mz']]); cam = V3([0.0, -12.0, 2.1])
root, info = FB.build(FH.expr(A['e']), detail=A['detail'], fur=A['fur'])
hm = info['hand_l']; hnd = V3(hm @ (0, .35, 0) if False else (hm @ __import__('mathutils').Vector((0, .35, 0))))
bl.world((.05, .045, .07), .5)
V, Q = HP.curtain(y=3.8); bl.make_mesh('curtain', V, Q, M.velvet('v', S.srgb('#3a0d12'), S.srgb('#a32a2a')))
bl.bevel_box('floor', (14, 14, .2), M.wood('fl', scale=.8, axis='X'), .02, loc=(0, -2, -.1))
n = (cam - m) / np.linalg.norm(cam - m) + (hnd - m) / np.linalg.norm(hnd - m); n /= np.linalg.norm(n)
mir, mt = M.new('mirror'); M.out(mt, M.principled(mt, color=(.93, .93, .93), metal=1.0, rough=.010))
r = A['mr']; rc = A['curve']; rr = np.linspace(0, r, 40)
gl = bl.lathe('glass', [(x, (x * x / (2 * rc) if rc else 0.0)) for x in rr], mir, seg=128)
mroot = bl.empty('mroot', tuple(m)); mroot.rotation_euler = Matrix(S.frame(n).tolist()).to_euler(); gl.parent = mroot
br = M.metal('brass', (.78, .52, .22), .22)
fr = bl.lathe('frame', [(r - .02, .015), (r, .04), (r + .05, .05), (r + .09, .02), (r + .09, -.04), (r - .02, -.06)], br, seg=128); fr.parent = mroot
bulb = M.emit('bulb', bl.kelvin(2900), 18)
for i in range(16):
    a = 2 * np.pi * i / 16
    b = bl.lathe('b', [(0.001, .05), (.03, .04), (.045, 0), (.03, -.04), (.001, -.05)][::-1], bulb, seg=24); b.parent = mroot; b.location = ((r + .05) * np.cos(a), (r + .05) * np.sin(a), .08)
bl.tube_mesh('stand', [(m[0] + .1, m[1] + .12, 0), (m[0] + .1, m[1] + .12, m[2] - .1)], .04, br)
bl.light('SPOT', (-2.0, -6.0, 6.8), (0, 0, 1.75), 2600, bl.kelvin(4300), .30, spot=32)
bl.light('AREA', (-3.5, 2.4, 3.8), (0, 0, 1.8), 170, bl.kelvin(6200), 1.2)
bl.light('AREA', (3.2, 2.2, 3.6), (0, .3, 1.6), 170, (1, .42, .25), 1.0)
bl.light('AREA', (0, -9, 2), (0, 0, 1.4), 60, (.5, .65, 1), 3)
c = bl.camera(tuple(cam), (.21, 0, 1.58), 73, fstop=2.0, focus=(0, -.4, 2))
for nm, p in (('hand', hnd), ('mirror', m)):
    bl.log(nm, bl.project(c, tuple(p), 1080, 1920))
bl.render(f"out/{A['name']}", A['w'], A['h'], A['spp'], border=(.56, .92, .46, .68) if A['crop'] else None)
