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
else:                                                                   # the stage's own boards and curtain, under the film's warm key
    from d1 import theatre as T
    tm = T.materials(); rng = np.random.default_rng(3); fw, nb = 7.4, 13; bw = fw / nb; y0, y1 = -3.2, 3.6
    for i in range(nb):
        x = -fw / 2 + bw * (i + .5)
        bl.bevel_box('board', (bw - .016, y1 - y0, .16), tm['boards'], .014, 2, loc=(x, (y0 + y1) / 2 + rng.normal() * .015, -.08 + rng.normal() * .006))
        for yy in (y0 + .4, -.7, 1.3, y1 - .5):
            for s_ in (-1, 1):
                bl.lathe('nail', [(.020, 0), (.016, .006), (.001, .008)], tm['thimble'], seg=14, loc=(x + s_ * bw * .30, yy + rng.normal() * .02, .0))
    T.velvet_curtain('back', -3.6, 3.6, 3.0, 0.0, 7.2, 6.5, .17, tm['velvet'], 4, nx=560, hem=.05)
    bl.light('SPOT', (-1.6, -9.8, 6.2), (0, 0, 2.0), 5000, bl.kelvin(4300), .16, spot=27, blend=.30, name='follow')
    bl.light('SPOT', (-.2, -.9, 5.6), (-.1, 2.75, 1.5), 380, (1, .50, .42), .5, spot=58, blend=1.0, name='glow_curtain')
    bl.light('AREA', (3.8, 2.8, 4.8), (0, 0, 2.2), 520, bl.kelvin(7000), 1.4)
    bl.light('AREA', (-3.6, 3.0, 3.2), (0, 0, 2.0), 240, (1, .40, .24), 1.2)
    bl.light('AREA', (2.8, -6.2, 1.4), (0, 0, 1.5), 90, (1, .78, .55), 2.8)
if A['view'] == 'face':
    V, Q = HP.curtain(y=4.4)
    bl.make_mesh('curtain', V, Q, M.velvet('v', S.srgb('#3a0d12'), S.srgb('#a32a2a')))
if A['outfit'] == 'duty' and cap:                                      # a soft fill on his hair alone, under the cap's shadow (it touches nothing else)
    hz = O.HEAD[2]; fills = [bl.light('AREA', (sx * 1.7, 2.3, hz + .9), (0, 0, hz - .05), 55, bl.kelvin(3900), .9, name='hair_fill') for sx in (-1, 1)]
    fills.append(bl.light('AREA', (0, -3.6, hz + .35), (0, 0, hz - .05), 26, bl.kelvin(4200), 1.6, name='hair_fill'))
    bl.unlink_light(fills, [o for o in bpy.data.objects if o.type in ('MESH', 'CURVES', 'CURVE', 'FONT') and not o.name.startswith(('o_hairclay', 'o_hair'))])
for v in A['views'].split(','):
    root.rotation_euler = (0, 0, R({'front': 0.0, '34': A['turn34'], 'back': 180.0, 'back34': 150.0, 'q': -25.0}[v]))
    if A['view'] == 'face':
        hz = O.HEAD[2]
        bl.camera((0, -11, hz + .06 + A['aimz']), (0, 0, hz - .04 + A['aimz']), A['flens'], fstop=1.6, focus=(0, -.45, hz))
    else:
        bl.camera((0, -14, 2.15), (0, 0, 2.02), A['lens'], fstop=3.2, focus=(0, -.40, 2.2))
    bl.render(f"out/{A['name']}_{v}", A['w'], A['h'], A['spp'])
