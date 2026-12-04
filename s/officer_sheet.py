# The young officer's sheet: his faces (head and shoulders, from the front and three-quarters) and full-length stills of both
# outfits (from the front and from behind, for the mirror). Frank's face-sheet light and the same red velvet curtain, raised to
# his height (his head is at 3.4, Frank's at 2.8).
#   view=face e=<expression> outfit=duty|off cap=1|0 views=front,34
#   view=full e=<expression> outfit=duty|off cap=1|0 views=front,back   (pose=watch: his left forearm up, checking his watch; views=q: turned 25 degrees)
import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, bpy, math
from jl import bl, sdf as S, mats as M
from jl import skin as HP
from d1 import officer as O, officer_head as OH
A = bl.args(view='face', e='polite', outfit='duty', cap=1, mask='bandit', views='front,34', w=520, h=580, spp=64, name='ofs', detail=1.0, fur=1.0, turn34=-32.0, pose='', lens=104.0, captip=0.0, shrug=0.0, flens=138.0, aimz=0.0, hunch=0.0)
bl.reset(); R = math.radians
cap = bool(int(A['cap'])) if A['outfit'] == 'duty' else False
root, info = O.build(OH.expr(A['e']), outfit=A['outfit'], cap=cap, mask=A['mask'], parts=('upper' if A['pose'] == 'cough' else 'bust') if A['view'] == 'face' else 'full',
                     detail=A['detail'], fur=A['fur'], headrot=OH.POSE.get(A['e'], (0, 0, 0)), pose=dict(l='watch', r='hang') if A['pose'] == 'watch' else dict(l='hang', r='cough') if A['pose'] == 'cough' else None,
                     cap_tip=A['captip'], shrug=A['shrug'], hunch=A['hunch'])
bl.world((.06, .055, .075), .6)
if A['view'] == 'face':
    up = O.HEAD[2] - 2.79                                               # Frank's face-sheet rig, moved up to his head
    bl.light('AREA', (-3.4, -5.0, 5.0 + up), (0, 0, 2.6 + up), 640, bl.kelvin(4500), 1.4)
    bl.light('AREA', (3.6, 2.6, 4.4 + up), (0, 0, 2.5 + up), 460, bl.kelvin(7200), 1.2)
    bl.light('AREA', (-3.4, 2.8, 2.9 + up), (0, 0, 2.5 + up), 210, (1, .38, .22), 1.0)
    bl.light('AREA', (2.8, -5, 1.6 + up), (0, 0, 2.4 + up), 60, (1, .78, .55), 2.5)
else:                                                                   # the same four, aimed at the whole of him
    bl.light('AREA', (-3.6, -5.4, 5.6), (0, 0, 2.2), 760, bl.kelvin(4600), 1.6)
    bl.light('AREA', (3.8, 2.8, 4.8), (0, 0, 2.2), 520, bl.kelvin(7000), 1.4)
    bl.light('AREA', (-3.6, 3.0, 3.2), (0, 0, 2.0), 240, (1, .40, .24), 1.2)
    bl.light('AREA', (2.8, -6.2, 1.4), (0, 0, 1.5), 90, (1, .78, .55), 2.8)
    bl.bevel_box('floor', (14, 14, .2), M.wood('fl', scale=.8, axis='X'), .02, loc=(0, -2, -.1))
V, Q = HP.curtain(y=4.4 if A['view'] == 'face' else 4.6)
bl.make_mesh('curtain', V, Q, M.velvet('v', S.srgb('#3a0d12'), S.srgb('#a32a2a')))
for v in A['views'].split(','):
    root.rotation_euler = (0, 0, R({'front': 0.0, '34': A['turn34'], 'back': 180.0, 'back34': 150.0, 'q': -25.0}[v]))
    if A['view'] == 'face':
        hz = O.HEAD[2]
        bl.camera((0, -11, hz + .06 + A['aimz']), (0, 0, hz - .04 + A['aimz']), A['flens'], fstop=1.6, focus=(0, -.45, hz))
    else:
        bl.camera((0, -14, 2.15), (0, 0, 2.02), A['lens'], fstop=3.2, focus=(0, -.40, 2.2))
    bl.render(f"out/{A['name']}_{v}", A['w'], A['h'], A['spp'])
