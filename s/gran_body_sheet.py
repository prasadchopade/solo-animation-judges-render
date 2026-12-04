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
if A['pose'] == 'rob' and A['bank']: hr[2] -= 42                       # she points at the teller, and looks round at us
turn = bl.empty('turn')
m = GB.materials()
root, info = GB.build(GH.expr(e), A['pose'], mask=A['mask'], detail=A['detail'], fur=A['fur'], headrot=tuple(hr), m=m)
root.parent = turn
if A['pose'] == 'rob' and A['bank']:
    from d1 import flats as F, theatre as T
    tm = T.materials(); pm = P.materials(tm)
    BL = np.array([1.02, .25, 0]); bank, binfo = F.bank(pm, tm, y=.30, lamp=12.0); bank.location = tuple(BL); bank.parent = turn
    gl = P.teller(pm, 'up', tuple(np.array(binfo['sill']) + BL), tuple(np.array(binfo['bell_top']) + BL), fuzz=2500)
    root.rotation_euler = (0, 0, R(70)); root.location = (-.34, -.10, 0)
else:
    root.rotation_euler = (0, 0, R(A['yaw']))
# the stage: boards under her, the curtain behind
bl.bevel_box('floor', (14, 14, .2), M.wood('fl', scale=1.6, axis='Y'), .02, loc=(0, 2, -.1))
V, Q = HP.curtain(y=3.6, w=8, z0=-.2, z1=7, folds=3.1, amp=.28)
bl.make_mesh('curtain', V, Q, M.velvet('v', S.srgb('#3a0d12'), S.srgb('#a32a2a')))
bl.world((.06, .055, .075), .6)
c = (0, 0, 1.15)
bl.light('AREA', (-3.4, -5.0, 4.4), c, 900, bl.kelvin(4500), 1.8, name='key')
bl.light('AREA', (3.6, 2.6, 3.8), c, 620, bl.kelvin(7200), 1.4, name='rim_cool')
bl.light('AREA', (-3.4, 2.8, 2.4), c, 300, (1, .38, .22), 1.2, name='rim_red')
bl.light('AREA', (2.8, -5, 1.2), c, 110, (1, .78, .55), 2.8, name='fill')
ls = bl.light('AREA', (.4, -1.6, .25), (.3, 0, .55), 40, bl.kelvin(5200), 1.4, size_y=.06, name='low_strip'); ls.visible_diffuse = False     # glossy-only: white enamel reads white
for v in A['views'].split(','):
    turn.rotation_euler = (0, 0, R({'front': 0.0, '34': A['turn34'], 'back': 180.0, 'back34': 155.0}[v]))
    for o in bpy.data.objects:
        if o.name.startswith('g_lensM'): o.hide_render = v != 'front'
        if o.name.startswith('g_lensT'): o.hide_render = v == 'front'
    if A['bank']: bl.camera((.25, -12, 1.55), (.25, 0, 1.30), 96, fstop=3.2, focus=(0, -.3, 1.4))
    else: bl.camera((0, -11, 1.22), (0, 0, 1.14), 142, fstop=2.6, focus=(0, -.2, 1.3))
    bl.render(f"out/{A['name']}_{v}", A['w'], A['h'], A['spp'])
