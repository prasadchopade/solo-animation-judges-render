import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, bpy, math
from jl import bl, sdf as S, hand as H, mats as M, garment as G
from d1 import frank_body as FB
from s.hand_test import skin_paint, clay_disp
from s.hand_test_parts import ring_mesh, curtain
A = bl.args(pose='cross', az=180.0, rx=90.0, ry=0.0, dx=0.0, dz=-.25, w=480, h=560, spp=64, name='hand')
bl.reset(); m = FB.materials(); root = bl.empty('root')
hd = H.Hand(A['pose'], FB.HandStyle())
o = bl.sculpt('hand', hd.f, (-1.40, -1.15, -1.10), (.98, 1.90, .60), .012, m['hskin'], disp=clay_disp, paint=skin_paint(hd)); o.parent = root
for nf, zc in zip(hd.nails, hd.nail_c):
    q = bl.sculpt('nail', nf, np.array(zc) - .17, np.array(zc) + .17, .009, m['nail']); q.parent = root
V, Q, uv = ring_mesh(.335, .35, -.60, -1.15, .035, 1.0); q = bl.make_mesh('cuff', V, Q, m['shirt'], uv=uv); q.parent = root
V, Q, uv = ring_mesh(.42, .50, -.78, -2.6, .06, 2.2); q = bl.make_mesh('sleeve', V, Q, m['tweed'], uv=uv / 2.5 * 2.2); q.parent = root
f = bl.fuzz('fz', V, Q, 9000, .07, .0022, m['fz'], np.tile(np.array(S.srgb('#6f8796')), (len(V), 1)), seed=4, lift=.5, curl=.9, col_jitter=.12); f.parent = root
for i in range(3):
    b = bl.lathe('b', [(.001, .02), (.05, .02), (.06, .0), (.001, -.01)][::-1], m['brass'], seg=32); b.parent = root; b.location = (.40 + .012 * i, -1.0 - .17 * i, .16); b.rotation_euler = (0, math.radians(68), 0)
from mathutils import Matrix
root.matrix_world = Matrix.Translation((A['dx'], 0, A['dz'])) @ Matrix.Rotation(math.radians(A['ry']), 4, 'Y') @ Matrix.Rotation(math.radians(A['az']), 4, 'Z') @ Matrix.Rotation(math.radians(A['rx']), 4, 'X')
bl.world((.05, .045, .06), .6)
bl.light('AREA', (-2.6, -3.4, 3.2), (0, 0, .3), 280, bl.kelvin(4300), 1.1)
bl.light('AREA', (3.0, 1.6, 2.0), (0, 0, .3), 230, bl.kelvin(7200), 1.0)
bl.light('AREA', (-2.4, 2.2, .2), (0, 0, .3), 80, (1.0, .35, .25), .8)
V, Q = curtain(y=3.2); bl.make_mesh('curtain', V + [0, 0, -3], Q, M.velvet('v', S.srgb('#3a0d12'), S.srgb('#a32a2a')))
bl.camera((0, -6.6, .2), (0, 0, .08), 52, fstop=.7, focus=(0, -.2, .4))
bl.render(f"out/{A['name']}", A['w'], A['h'], A['spp'])
