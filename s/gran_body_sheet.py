# The grandmother, all of her, in Frank's light against the red velvet: one pose per job.
#   pose=stand|giggle|laugh|moved|curtsy|rob  views=front,34,back  bank=1 (rob: at the bank's counter, the teller's hands up)
import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, bpy, math
from mathutils import Matrix
from jl import bl, sdf as S, mats as M
from jl import skin as HP
from d1 import gran_head as GH, gran_body as GB, props as P
A = bl.args(pose='stand', e='', views='front,34,back', w=540, h=960, spp=64, name='gb', detail=1.0, fur=1.0, mask='bandit', bank=0, turn34=-35.0, yaw=0.0)
bl.reset(); R = math.radians
EX = dict(stand='neutral', giggle='giggle', laugh='laugh', moved='moved', curtsy='curtsy', rob='robber')
e = A['e'] or EX[A['pose']]
hr = list(GH.POSE.get(e, (0, 0, 0)))
if A['pose'] == 'rob' and A['bank']: hr[2] += 4                        # she points at the teller, and grins at it
turn = bl.empty('turn')
m = GB.materials()
# the bag: frame 0's way of carrying it (riding up her forearm, the mugs apart), each pose's numbers checked against her sleeve
BAGS = dict(stand=dict(rest=.06, hook_at=.65, mug_lean=14.0, bag_yaw=10.0), giggle=dict(rest=.06, hook_at=.50, mug_lean=10.0, bag_yaw=0.0))
root, info = GB.build(GH.expr(e), A['pose'], mask=A['mask'], detail=A['detail'], fur=A['fur'], headrot=tuple(hr), m=m, **BAGS.get(A['pose'], {}))
root.parent = turn
STAGE = not (A['pose'] == 'rob' and A['bank'])                       # on the film's own stage (its planks, its back curtain), a little upstage
if STAGE: turn.location = (0, 1.2, 0)
if A['pose'] == 'rob' and A['bank']:
    from d1 import flats as F, theatre as T
    tm = T.materials(); pm = P.materials(tm)
    BL = np.array([1.02, .25, 0]); bank, binfo = F.bank(pm, tm, y=.30, lamp=12.0); bank.location = tuple(BL); bank.parent = turn
    gl = P.teller(pm, 'up', tuple(np.array(binfo['sill']) + BL), tuple(np.array(binfo['bell_top']) + BL), fuzz=2500)
    root.rotation_euler = (0, 0, R(35)); root.location = (-.48, -.18, 0)
else:
    root.rotation_euler = (0, 0, R(A['yaw']))
# the stage: the film's boards and back curtain (or, at the bank, the old floor and curtain)
if STAGE:
    from d1 import theatre as T
    T.build(T.materials(), (0, -9.8, 1.22), foot_power=0, boards='calm', apron='plain')
    for o in bpy.data.objects:
        if o.name.startswith(('swag', 'fringe', 'braid', 'fb', 'shell')): o.hide_render = True
else:
    bl.bevel_box('floor', (14, 14, .2), M.wood('fl', scale=1.6, axis='Y'), .02, loc=(0, 2, -.1))
    V, Q = HP.curtain(y=3.6, w=8, z0=-.2, z1=7, folds=3.1, amp=.28)
    bl.make_mesh('curtain', V, Q, M.velvet('v', S.srgb('#3a0d12'), S.srgb('#a32a2a')))
bl.world((.06, .055, .075), .6)
dy = 1.2 if STAGE else 0.0; c = (0, dy, 1.15)
bl.light('AREA', (-3.4, -5.0 + dy, 4.4), c, 900, bl.kelvin(4100), 1.8, name='key')                 # the film's warm key
bl.light('AREA', (3.6, 2.6 + dy, 3.8), c, 620, bl.kelvin(7200), 1.4, name='rim_cool')
bl.light('AREA', (-3.4, 2.8 + dy, 2.4), c, 300, (1, .38, .22), 1.2, name='rim_red')
bl.light('AREA', (2.8, -5 + dy, 1.2), c, 110, (1, .78, .55), 2.8, name='fill')
ls = bl.light('AREA', (.4, -1.6 + dy, .25), (.3, dy, .55), 40, bl.kelvin(5200), 1.4, size_y=.06, name='low_strip'); ls.visible_diffuse = False     # glossy-only: white enamel reads white
for o in bpy.data.objects:                                              # the curtain stays out of her lenses
    if o.type == 'MESH' and (o.name.startswith('curtain') or any(ms.material is not None and 'velvet' in ms.material.name for ms in o.material_slots)): o.visible_glossy = False
for v in A['views'].split(','):
    turn.rotation_euler = (0, 0, R({'front': 0.0, '34': A['turn34'], 'back': 180.0, 'back34': 155.0}[v]))
    for o in bpy.data.objects:
        if o.name.startswith('g_lensM'): o.hide_render = v != 'front'
        if o.name.startswith('g_lensT'): o.hide_render = v == 'front'
    if A['bank']: bl.camera((.25, -12, 1.55), (.25, 0, 1.30), 96, fstop=3.2, focus=(0, -.3, 1.4))
    else: bl.camera((0, -11 + dy, 1.22), (0, dy, 1.14), 132 if A['pose'] == 'stand' else 142, fstop=2.6, focus=(0, -.2 + dy, 1.3))
    bl.render(f"out/{A['name']}_{v}", A['w'], A['h'], A['spp'])
