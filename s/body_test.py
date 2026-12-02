import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, bpy, math
from mathutils import Matrix
from jl import bl, sdf as S, mats as M
from d1 import frank, frank_head as FH, frank_body as FB
from s import hand_test_parts as HP
A = bl.args(e='smug', az=0.0, w=540, h=720, spp=40, name='body', detail=.7, fur=.6, mirror=0)
bl.reset()
root, info = FB.build(FH.expr(A['e']), detail=A['detail'], fur=A['fur'])
root.rotation_euler = (0, 0, math.radians(A['az']))
bl.world((.06, .055, .075), .6)
bl.light('AREA', (-3.4, -5.0, 5.2), (0, 0, 1.7), 620, bl.kelvin(4600), 1.5)
bl.light('AREA', (3.6, 2.6, 4.2), (0, 0, 1.7), 420, bl.kelvin(7000), 1.2)
bl.light('AREA', (-3.4, 2.8, 2.6), (0, 0, 1.6), 200, (1, .40, .24), 1.0)
bl.light('AREA', (2.6, -6, 1.2), (0, 0, 1.2), 70, (1, .78, .55), 2.5)
V, Q = HP.curtain(y=4.6)
bl.make_mesh('curtain', V, Q, M.velvet('v', S.srgb('#3a0d12'), S.srgb('#a32a2a')))
bl.bevel_box('floor', (14, 14, .2), M.wood('fl', scale=.8, axis='X'), .02, loc=(0, -2, -.1))
bl.camera((0, -13, 2.1), (0, 0, 1.62), 74, fstop=1.6, focus=(0, -.5, 1.7))
bl.render(f"out/{A['name']}", A['w'], A['h'], A['spp'])
