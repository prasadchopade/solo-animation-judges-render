import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, bpy
from jl import bl, sdf as S, mats as M
from d1 import frank, frank_head as FH
from s import hand_test_parts as HP
A = bl.args(e='smug', az=0.0, w=600, h=640, spp=56, name='face', hh=.016)
bl.reset()
root, hd = frank.head(FH.expr(A['e']), h=A['hh'])
root.rotation_euler = (np.radians(-4), 0, np.radians(A['az']))
# collar, so the neck doesn't float
shirt = M.cloth('shirt', srgb('#efe9da') if False else S.srgb('#efe9da'), S.srgb('#ddd5c4'), uvscale=60, kind='plain', flecks=0)
V, Q, uv = HP.ring_mesh(.52, .60, -.98, -1.35, .05, 1.0, flat=1.0)
o = bl.make_mesh('collar', V[:, [0, 2, 1]] + [0, .13, 0], Q[:, ::-1], shirt, uv=uv)
sh = M.cloth('tw', S.srgb('#41586b'), S.srgb('#8aa1ad'), uvscale=24, kind='herringbone', fleck=S.srgb('#d8785a'), width=6)
bl.sculpt('shoulders', S.union(S.ellip((0, .15, -2.0), (1.35, .8, .85)), k=.1), (-1.6, -1, -2.6), (1.6, 1.2, -1.0), .03, sh, uv=lambda P, N: np.stack([np.arctan2(P[:, 0], -P[:, 1]), P[:, 2]], 1))
bl.world((.06, .05, .065), .6)
bl.light('AREA', (-3.2, -4.6, 3.6), (0, 0, 0), 520, bl.kelvin(4300), 1.6)
bl.light('AREA', (3.4, 2.4, 2.2), (0, 0, 0), 420, bl.kelvin(7500), 1.2)
bl.light('AREA', (-3.4, 2.6, .6), (0, 0, 0), 150, (1, .38, .22), 1.0)
bl.light('AREA', (2.6, -5, -1.2), (0, 0, 0), 60, (1, .75, .5), 2.5)
V, Q = HP.curtain(y=4.6)
bl.make_mesh('curtain', V + [0, 0, -3], Q, M.velvet('v', S.srgb('#3a0d12'), S.srgb('#a32a2a')))
bl.camera((0, -10.5, .15), (0, 0, -.12), 82, fstop=.9, focus=(0, -.7, .1))
bl.render(f"out/{A['name']}", A['w'], A['h'], A['spp'])
