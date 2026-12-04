import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, bpy, math
from jl import bl, sdf as S, mats as M
from d2 import toyman as TM
A = bl.args(e='oath', az=0.0, w=540, h=760, spp=48, name='toy', detail=.8, close=0)
bl.reset()
root, info = TM.build(A['e'], detail=A['detail'])
root.rotation_euler = (0, 0, math.radians(A['az']))
bl.world((.05, .05, .07), .7)
bl.light('AREA', (-3.4, -5.0, 5.0), (0, 0, 1.8), 560, bl.kelvin(5000), 1.8)
bl.light('AREA', (3.6, 2.6, 4.2), (0, 0, 1.7), 520, (1, .42, .25), 1.4)
bl.light('AREA', (-3.4, 2.8, 2.6), (0, 0, 1.6), 380, (.35, .55, 1), 1.4)
bl.light('AREA', (2.6, -6, 1.2), (0, 0, 1.2), 60, (.8, .85, 1), 2.5)
bl.bevel_box('floor', (14, 14, .2), M.glossblack('gf'), .02, loc=(0, -2, -.1))
bl.bevel_box('wall', (14, .2, 12), M.plain('wl', (.015, .016, .03), .6), .02, loc=(0, 5, 4))
if A['close']: bl.camera((0, -11, 2.85), (0, 0, 2.75), 112, fstop=2, focus=(0, -.4, 2.8))
else: bl.camera((0, -13, 2.1), (0, 0, 1.72), 72, fstop=2.4, focus=(0, -.4, 1.9))
bl.render(f"out/{A['name']}", A['w'], A['h'], A['spp'])
