import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, bpy, math
from jl import bl, sdf as S, mats as M
from d1 import judges as J
from s import hand_test_parts as HP
A = bl.args(j='clause', az=0.0, w=520, h=640, spp=56, name='j', e='', e2='', body=0.0, turn=0.0)
bl.reset(); m = J.mats(); j = A['j']
if j == 'clause': root, head = J.clause(m, A['e'] or 'polite', turn=A['turn'])
if j == 'chatty': root, head = J.chatty(m, A['e'] or 'hype', turn=A['turn'])
if j == 'grock': root, head = J.grock(m, A['e'] or 'roast', turn=A['turn'])
if j == 'gemmini': root, head = J.gemmini(m, A['e'] or 'wow', A['e2'] or 'doubt', turn=(A['turn'], A['turn']))
root.rotation_euler = (0, 0, math.radians(A['az']))
bl.world((.06, .055, .075), .7)
bl.light('AREA', (-2.0, -3.0, 2.2), (0, 0, -.2), 95, bl.kelvin(3900), 1.0)
bl.light('AREA', (2.2, 1.6, 1.4), (0, 0, -.2), 85, bl.kelvin(7500), .8)
bl.light('AREA', (-2.2, 1.8, .6), (0, 0, -.3), 45, (1, .40, .24), .7)
bl.light('AREA', (0, -3.5, .2), (0, 0, -.2), 10, (1, .8, .6), 2.0)
V, Q = HP.curtain(y=2.6, w=5, z0=-2, z1=4, folds=5, amp=.14); bl.make_mesh('curtain', V, Q, M.velvet('v', S.srgb('#3a0d12'), S.srgb('#a32a2a'), 2))
bl.bevel_box('table', (8, 8, .1), M.wood('fl', scale=1.6, axis='X'), .02, loc=(0, 0, -1.30))
bl.camera((0, -6.2, .15), (0, 0, -.33), 72, fstop=2.2, focus=(0, -.2, 0))
bl.render(f"out/{A['name']}", A['w'], A['h'], A['spp'])
