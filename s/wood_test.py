import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, bpy, math
from jl import bl, sdf as S, mats as M
from d3 import woodman as WM
from jl import skin as HP
A = bl.args(e='oath', az=0.0, w=540, h=760, spp=48, name='wood', detail=.8, close=0)
bl.reset()
root, info = WM.build(A['e'], detail=A['detail'])
root.rotation_euler = (0, 0, math.radians(A['az']))
bl.world((.07, .065, .07), .7)
bl.light('AREA', (-3.4, -5.0, 5.0), (0, 0, 1.8), 560, bl.kelvin(4300), 1.4)
bl.light('AREA', (3.6, 2.6, 4.2), (0, 0, 1.7), 420, bl.kelvin(7000), 1.2)
bl.light('AREA', (-3.4, 2.8, 2.6), (0, 0, 1.6), 200, (1, .55, .24), 1.0)
bl.light('AREA', (2.6, -6, 1.2), (0, 0, 1.2), 60, (1, .78, .55), 2.5)
V, Q = HP.curtain(y=4.6); bl.make_mesh('curtain', V, Q, M.velvet('v', S.srgb('#06343a'), S.srgb('#2f9ea3')))
bl.bevel_box('floor', (14, 14, .2), M.wood('fl', scale=.8, axis='X'), .02, loc=(0, -2, -.1))
if A['close']: bl.camera((0, -11, 2.85), (0, 0, 2.80), 128, fstop=1.6, focus=(0, -.4, 2.9))
else: bl.camera((0, -13, 2.1), (0, 0, 1.72), 72, fstop=2, focus=(0, -.4, 1.9))
bl.render(f"out/{A['name']}", A['w'], A['h'], A['spp'])
