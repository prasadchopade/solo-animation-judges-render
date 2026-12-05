# THE FRIDAY ROBBER, P4 segment E (45.03-47.76 s): her door. Pictures on twos, picture i at t = 45.03 + i/15.
#   shot=29  (i 0-19, DR2's camera)  she opens her door, unmasked; he aims the banana like a pistol from a step back, his whistle on
#            its chain over his jumper (the one piece of his uniform); "Stick 'em up, dear." in her voice, badly (o02_stick.wav, from 44.90)
#   shot=30  (i 20-40, DG's camera)  her real laugh (g03_laugh.wav, from 46.22): hands up, head back, shoulders shaking
# Every picture is a pure function of i (no randomness). A pose that comes back is the same picture: each distinct state is rendered
# once. One plate per shot (a whole picture), then only what moves: a box round everything that differs from the plate, grown to
# take in the shadows those things throw (cast from each light onto the floors and walls), laid over the plate in linear light with
# a feathered edge, finished like frame 0. A state whose box would cover most of the frame is rendered whole.
#   preview=1: small and fast (the motion and the safe zone, judged at phone size); the same states and boxes.
import sys, os, json, time, math; sys.path.insert(0, os.getcwd())
import numpy as np, bpy
from mathutils import Matrix, Vector
from jl import bl, sdf as S, mats as M, post, hand as H
from d1 import officer as O, officer_head as OH, gran_head as GH, gran_body as GB, gran_moves as MV, props as P, flats as F, theatre as T
A = bl.args(shot='29', w=1080, h=1920, spp=48, detail=1.0, fur=1.0, name='p4E', margin=36, feather=16, whole=.80, only='', foot=14.0)
R = math.radians; W, H_ = int(A['w']), int(A['h']); SHOT = str(A['shot'])
OUT = 'out/' + A['name']; os.makedirs(OUT, exist_ok=True)
T0 = 45.03; tpic = lambda i: T0 + i / 15
SAFE_C = (237 / 540, 451 / 960)
LOG = dict(shot=SHOT, args=A, states={}, pictures=[])

# ------------------------------------------------------------------------------------------------ who stands where (stage units)
DOOR_Y = .40
HIM = ((1.45, -.80, 0.0), 288.52)                     # a step back from her; yaw puts his aim (O.DROP 'pistol_aim') at her chest
HER = ((0.0, .52, .20), 25.0)                         # in her doorway, on the hall floor, turned to him
HIS_HEAD = (-4, -6, -40)                              # looking at her down his arm
CAM29 = ((-2.40, -3.70, 1.70), (.50, -.12, 1.55), 32.0, 5.6, (.62, -.10, 1.85))   # both whole inside the safe zone, her doorway to his boots
CAM30 = ((1.15, -1.85, 1.66), (.0, .48, 1.55), 44.0, 2.8, (.0, .44, 1.70))


def aim(cam, subj, want, lens):
    cam, subj = np.asarray(cam, float), np.asarray(subj, float); T_ = subj.copy(); fpx = W * lens / 24
    for _ in range(40):
        f = T_ - cam; f /= np.linalg.norm(f); r = np.cross(f, (0, 0, 1.0)); r /= np.linalg.norm(r); u = np.cross(r, f)
        d = subj - cam; z = d @ f; px = W / 2 + fpx * (d @ r) / z; py = H_ / 2 - fpx * (d @ u) / z
        T_ = T_ + r * (px - want[0] * W) * z / fpx - u * (py - want[1] * H_) * z / fpx
    return tuple(T_)


# ------------------------------------------------------------------------------------------------ the moves, as functions of i
# his mouth, from the take's loudness (RMS over 1/15 s round each picture, the mouth a frame ahead of the sound):
# 0 shut (her voice's pursed lips), 1 a little open, 2 open, 3 wide. Worked out from voice_locked/o02_stick.wav (not in the cloud).
MOUTH29 = [0, 2, 1, 2, 3, 3, 0, 0, 2, 2, 3, 3, 1, 1, 0, 0, 0, 0, 0, 0]
SHAPES = {0: dict(open=0.0), 1: dict(open=.20, purse=.62), 2: dict(open=.38, purse=.45, wide=-.18), 3: dict(open=.58, purse=.28, wide=-.05, teeth=1)}
DOOR = [18.0, 62.0, 88.0, 96.0]                       # the leaf's swing in, then open (96)
WALK = [(.30, 1.25), (.28, 1.17), (.20, .99), (.10, .78), (.03, .60), (0.0, .52)]   # she steps up into the doorway as it opens
REST_R = ((-.385, .07, .745), (-.37, .01, .535), 'rest', (0, -.12, -1), (1, .15, 0))
REST_L = ((.385, .07, .745), (.37, .01, .535), 'rest', (0, -.12, -1), (-1, .15, 0))
LAUGH_R = GB.POSES['laugh']['r']; LAUGH_L = GB.POSES['laugh']['l']


def state29(i):
    """(key, pose) of picture i in shot 29."""
    door = DOOR[min(i, 3)]; w = WALK[min(i, 5)]; bob = .012 if i in (1, 3) else 0.0
    face = 'oh' if i < 16 else 'hold'                 # from 46.10 she's holding the laugh in
    s = MOUTH29[i]
    return (round(door, 1), w, bob, face, s), dict(door=door, at=(w[0], w[1], HER[0][2] + bob), face=face, mouth=s)


# her laugh: loudness of g03_laugh.wav round each picture (same method), in dB, pictures 20-40
LOUD30 = [-17, -39, -81, -83, -55, -30, -19, -43, -18, -27, -18, -20, -21, -17, -44, -32, -29, -34, -77, -89, -95]
LPOSE = dict(                                         # e: arms rest -> up; head (deg); lean (deg, - back); up: shoulders (stage units); open: mouth
    L0=dict(e=.70, head=(-12, -3, 4), lean=-2.0, up=.010, open=.90, hand=.02),
    L1=dict(e=.85, head=(-19, -5, 5), lean=-4.0, up=.004, open=.62),
    L2=dict(e=1.0, head=(-27, -4, 4), lean=-7.0, up=.020, open=.78, neck=-.012, hand=.045),     # the breath in, silent, head right back
    A1=dict(e=1.0, head=(-25, -9, 6), lean=-6.0, up=.022, open=.95, neck=-.012, hand=.035),
    A2=dict(e=1.0, head=(-24, 2, 2), lean=-5.5, up=.020, open=.92, neck=-.010, hand=.030),
    B1=dict(e=1.0, head=(-16, -5, 5), lean=-3.0, up=.000, open=.55, hand=-.010),
    B2=dict(e=1.0, head=(-17, -1, 3), lean=-3.5, up=.004, open=.58),
    C=dict(e=1.0, head=(-13, -3, 4), lean=-2.0, up=-.006, open=.42, hand=-.025),
    S1=dict(e=.80, head=(-9, 1, 4), lean=-1.5, up=-.004, open=.34),
    S2=dict(e=.62, head=(-6, 2, 4), lean=-1.0, up=-.006, open=.26),
)


def seq30():
    out, a = [], 0
    for j, db in enumerate(LOUD30):
        i = 20 + j
        if i == 20: k = 'L0'
        elif i == 21: k = 'L1'
        elif i in (22, 23, 24): k = 'L2'
        elif i >= 38: k = 'S1'
        elif db >= -22: k = ('A1', 'A2')[a % 2]; a += 1
        elif db >= -36: k = 'B1'
        else: k = 'C'
        out.append(k)
    return out


SEQ30 = seq30()


# ------------------------------------------------------------------------------------------------ the set: her door, a little hall
bl.reset(); bpy.context.scene.render.use_persistent_data = True
tm = T.build(T.materials(), foot_power=A['foot'], boards='calm', apron='plain')
pm = P.materials(tm)
GH.OPTS.update(brows='arch', fins=True, seat=False)
door = F.front_door(pm, tm, y=DOOR_Y); bpy.context.view_layer.update()
LEAF = [(o, o.matrix_world.copy()) for o in bpy.data.objects
        if o.name.startswith(('door_leaf', 'door_panel', 'door_rail', 'door_mount', 'door_knocker', 'door_letterbox', 'door_slot', 'door_knob'))]


def set_door(ang):
    hinge = Matrix.Translation((-.62, DOOR_Y + .018, 0)) @ Matrix.Rotation(R(ang), 4, 'Z') @ Matrix.Translation((.62, -(DOOR_Y + .018), 0))
    for o, m0 in LEAF: o.matrix_world = hinge @ m0


wallp = M.plain('hall_wall', S.srgb('#5b3b2c'), .8, bump_s=.2, scale=4); flo = M.wood('hall_floor', scale=1.4, axis='Y')
bl.bevel_box('hall_floor', (2.4, 2.0, .2), flo, .01, 2, loc=(0, DOOR_Y + 1.02, .10))
bl.bevel_box('hall_back', (2.4, .1, 3.2), wallp, .01, 2, loc=(0, DOOR_Y + 2.0, 1.6))
for s_ in (-1, 1): bl.bevel_box('hall_side', (.1, 2.0, 3.2), wallp, .01, 2, loc=(s_ * 1.2, DOOR_Y + 1.02, 1.6))
bl.bevel_box('hall_ceil', (2.4, 2.0, .1), wallp, .01, 2, loc=(0, DOOR_Y + 1.02, 3.05))
bl.bevel_box('hall_runner', (.70, 1.7, .012), M.plain('hall_rug', S.srgb('#7a2e22'), .9, sheen=.4, bump_s=.4, scale=9), .004, 1, loc=(.05, DOOR_Y + 1.05, .206))
# the planes shadows land on (for the boxes): (axis, value, keep(p)) -- the stage floor, the hall floor, the wall's face, the hall's walls
PLANES = [(2, 0.0, lambda p: p[1] < DOOR_Y), (2, .2, lambda p: p[1] >= DOOR_Y and abs(p[0]) < 1.2), (1, DOOR_Y - .01, lambda p: abs(p[0]) < 1.7 and p[2] < 3.7),
          (1, DOOR_Y + 1.95, lambda p: abs(p[0]) < 1.2), (0, -1.15, lambda p: DOOR_Y < p[1] < DOOR_Y + 2), (0, 1.15, lambda p: DOOR_Y < p[1] < DOOR_Y + 2)]

# ------------------------------------------------------------------------------------------------ the people
HM = GB.materials(); HERB = {}


def her_build(E, pose, headrot, arms, at, up=0.0, neck=0.0):
    t = time.time()
    root, info = GB.build(E, pose, mask='none', detail=A['detail'], fur=A['fur'], headrot=headrot, m=HM, arms=arms, neck_off=(0, 0, neck), reuse=HERB.get('info'))
    root.location = at; root.rotation_euler = (0, 0, R(HER[1])); info['up'].location.z += up
    HERB['info'] = info
    for o in bpy.data.objects:                         # three-quarters to us: thin glass, so both eyes read (frame 0's rule)
        if o.name.startswith('g_lensM'): o.hide_render = True
        if o.name.startswith('g_lensT'): o.hide_render = False
    bpy.context.view_layer.update(); return time.time() - t


def her_objs():
    info = HERB['info']; return [o for o in info['root'].children_recursive if o.type in ('MESH', 'CURVES')]


def arm_lerp(a, b, e):
    el = tuple(np.array(a[0]) + (np.array(b[0]) - np.array(a[0])) * e); wr = tuple(np.array(a[1]) + (np.array(b[1]) - np.array(a[1])) * e)
    hp = MV.hblend(a[2], b[2], e) if 0 < e < 1 else (a[2] if e <= 0 else b[2])
    fy = tuple(MV.unit(np.array(a[3]) + (np.array(b[3]) - np.array(a[3])) * e)); fc = tuple(MV.unit(np.array(a[4]) + (np.array(b[4]) - np.array(a[4])) * e))
    return (el, wr, hp, fy, fc)


HEADS = {}


def him_build():
    t = time.time()
    root, info = O.build(OH.expr('voice', **SHAPES[0]), outfit='off', cap=False, mask='bandit', pose=dict(l='hang', r='pistol_aim'), detail=A['detail'], fur=A['fur'],
                         headrot=HIS_HEAD, pm=pm, whistle=True)
    root.location = HIM[0]; root.rotation_euler = (0, 0, R(HIM[1])); root.scale = (O.SC,) * 3
    HEADS[0] = info['head']
    for s in (1, 2, 3): HEADS[s] = O.swap_head(info, OH.expr('voice', **SHAPES[s]), cap=False, mask='bandit', fur=A['fur'], detail=A['detail'])
    bpy.context.view_layer.update()
    return root, info, time.time() - t


def show_mouth(s):
    for k, hr in HEADS.items():
        for o in [hr] + list(hr.children_recursive): o.hide_render = k != s
    bpy.context.view_layer.update()


# ------------------------------------------------------------------------------------------------ light, camera
def lights(faces, hall=True):
    bl.world((.030, .030, .045), .40); mid = tuple(np.mean(np.array(faces), 0) + [0, 0, -.6])
    bl.light('SPOT', (-1.6, -9.8, 6.2), mid, 4600, bl.kelvin(4300), .16, spot=24, blend=.35, name='follow')
    bl.light('SPOT', (-.2, -.9, 5.6), (-.1, 2.75, 1.5), 300, (1, .50, .42), .5, spot=58, blend=1.0, name='glow_curtain')
    bl.light('AREA', (-3.0, -4.6, 2.6), mid, 70, bl.kelvin(4200), 1.4, name='side_fill')
    for i, fc in enumerate(faces):
        bl.light('SPOT', tuple(np.array(fc) + [-1.4, -3.2, 1.8]), tuple(fc), 700, bl.kelvin(4100), .14, spot=10, blend=.55, name='face_key%d' % i)
    if hall:
        bl.light('AREA', (.2, DOOR_Y + 1.5, 2.7), (0, DOOR_Y + .2, 1.5), 90, bl.kelvin(2600), .8, name='hall_lamp')


def light_pos():
    out = []
    for o in bpy.data.objects:
        if o.type == 'LIGHT' and o.data.energy >= 80: out.append(np.array(o.matrix_world.translation))
    return out


def project(cam, pts):
    from bpy_extras.object_utils import world_to_camera_view
    sc = bpy.context.scene; sc.render.resolution_x, sc.render.resolution_y = W, H_
    q = [world_to_camera_view(sc, cam, Vector([float(v) for v in p])) for p in pts]
    return np.array([[c.x * W, (1 - c.y) * H_] for c in q if c.z > 0])


def points(objs, n=250):
    dg = bpy.context.evaluated_depsgraph_get(); pts = []
    for o in objs:
        if o.hide_render: continue
        mw = np.array(o.matrix_world)
        if o.type == 'MESH':
            ev = o.evaluated_get(dg); me = ev.to_mesh(); k = len(me.vertices)
            if k:
                co = np.empty(k * 3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)[::max(1, k // n)]; pts.append(co @ mw[:3, :3].T + mw[:3, 3])
            ev.to_mesh_clear()
        elif o.type == 'CURVES':
            try:
                at_ = o.data.attributes['position'].data; co = np.empty(len(at_) * 3, np.float32); at_.foreach_get('vector', co); co = co.reshape(-1, 3)[::max(1, len(at_) // n)]
                pts.append(co @ mw[:3, :3].T + mw[:3, 3])
            except Exception:
                pts.append(np.array([list(o.matrix_world @ Vector(c)) for c in o.bound_box]))
    return np.concatenate(pts) if pts else np.zeros((0, 3))


def shadows(pts, L):
    """Where each point's shadow lands, cast from each light onto the nearest receiving plane behind it."""
    out = []
    for lp in L:
        for p in pts[::6]:
            d = p - lp; best = None
            for ax, v, ok in PLANES:
                if abs(d[ax]) < 1e-6: continue
                t = (v - lp[ax]) / d[ax]
                if t <= 1.0: continue
                q = lp + d * t
                if ok(q) and (best is None or t < best[0]): best = (t, q)
            if best is not None: out.append(best[1])
    return np.array(out) if out else np.zeros((0, 3))


def box_of(cam, pts):
    q = project(cam, pts)
    if len(q) == 0: return None
    return [q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()]


def grow(b, c):
    if b is None: return c
    if c is None: return b
    return [min(b[0], c[0]), min(b[1], c[1]), max(b[2], c[2]), max(b[3], c[3])]


def safe_log(tag, cam, groups):
    for g, objs in groups.items():
        b = box_of(cam, points(objs))
        if b is None: continue
        sx, sy = 1080 / W, 1920 / H_; b = [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy]
        out = [w for w, c in (('right', b[2] > 950), ('top', b[1] < 269), ('bottom', b[3] > 1536), ('left', b[0] < 0)) if c]
        bl.log(f'SAFE {tag} {g}: x {b[0]:.0f}..{b[2]:.0f} y {b[1]:.0f}..{b[3]:.0f}', 'OUTSIDE ' + ','.join(out) if out else 'inside')


# ------------------------------------------------------------------------------------------------ the shot's states
if SHOT == '29':
    pics = list(range(0, 20)); keys = {}; poses = {}
    for i in pics:
        k, p = state29(i); keys[i] = k; poses[k] = p
    PLATE = state29(6)[0]                             # (= picture 6: door open, her there, 'oh', mouth shut)
    tb = time.time(); rt, hinfo, t_him = him_build(); hl = bpy.data.objects
    set_door(96.0)
    t_her = her_build(GH.expr('oh'), 'stand', GH.POSE['oh'], {'bag': None, 'r': REST_R, 'l': REST_L}, (0.0, .52, .20))
    lights([np.array(hinfo['head'].matrix_world.translation), np.array(HERB['info']['head'].matrix_world.translation)])
    loc, tgt, lens, fs, foc = CAM29; tgt = aim(loc, tgt, SAFE_C, lens); cam = bl.camera(loc, tgt, lens, fstop=fs, focus=foc)
    LOG['camera'] = dict(loc=loc, target=[round(x, 4) for x in tgt], lens=lens, fstop=fs, focus=foc)
    him_objs = [o for o in rt.children_recursive if o.type in ('MESH', 'CURVES')]
    head_objs = lambda: [o for hr in HEADS.values() for o in [hr] + list(hr.children_recursive) if o.type in ('MESH', 'CURVES')]
    HOLE = [(-.64, DOOR_Y, .2), (.64, DOOR_Y, .2), (-.64, DOOR_Y, 2.82), (.64, DOOR_Y, 2.82), (-1.48, DOOR_Y, 1.3), (-.98, DOOR_Y, 2.3)]
    LOG['build_s'] = round(time.time() - tb, 1)

    def apply(k):
        p = poses[k]; t = time.time(); set_door(p['door'])
        E = GH.expr('oh') if p['face'] == 'oh' else MV.face_blend('oh', 'giggle', .6)
        hr = GH.POSE['oh'] if p['face'] == 'oh' else (2, 5, 1)
        her_build(E, 'stand', hr, {'bag': None, 'r': REST_R, 'l': REST_L}, p['at'])
        show_mouth(p['mouth']); return time.time() - t

    def moving(k):
        """What differs from the plate: (objects, extra world points that bound it, does it cast new shadows)."""
        p, q = poses[k], poses[PLATE]; objs, extra, shade = [], [], False
        if p['door'] != q['door'] or p['at'] != q['at']:
            objs += her_objs() + [o for o, _ in LEAF]; extra += HOLE; shade = True
        elif p['face'] != q['face']:
            objs += [o for o in her_objs() if o.name.startswith(('g_head', 'g_eye', 'g_lid', 'g_mouth', 'g_lash', 'g_brow', 'g_hair', 'g_glass', 'g_lens', 'g_teeth', 'g_tongue', 'g_lip'))]
        if p['mouth'] != q['mouth']:
            objs += head_objs()
        return objs, extra, shade
    GROUPS = lambda: dict(him=lambda: him_objs, banana=lambda: [o for o in him_objs if o.name.startswith('o_banana')], her=her_objs)
else:
    pics = list(range(20, 41)); keys = {i: SEQ30[i - 20] for i in pics}; poses = {k: LPOSE[k] for k in set(keys.values())}
    PLATE = 'C'
    tb = time.time(); set_door(96.0)

    def apply(k):
        p = LPOSE[k]; t = time.time(); e = p['e']
        lift_ = lambda a: (tuple(np.array(a[0]) + [0, 0, p.get('hand', 0) * .5]), tuple(np.array(a[1]) + [0, 0, p.get('hand', 0)])) + tuple(a[2:])   # her hands bounce with the laugh
        arms = {'r': lift_(arm_lerp(REST_R, LAUGH_R, e)), 'l': lift_(arm_lerp(REST_L, LAUGH_L, e)), 'lean': p['lean'], 'bag': None}
        E = GH.expr('laugh', open=p['open'], teeth=1 if p['open'] > .5 else 0)
        her_build(E, 'laugh', p['head'], arms, HER[0], up=p['up'], neck=p.get('neck', 0.0)); return time.time() - t
    t_her = apply('C'); LOG['build_s'] = round(time.time() - tb, 1)
    lights([np.array(HERB['info']['head'].matrix_world.translation)])
    loc, tgt, lens, fs, foc = CAM30; tgt = aim(loc, tgt, SAFE_C, lens); cam = bl.camera(loc, tgt, lens, fstop=fs, focus=foc)
    LOG['camera'] = dict(loc=loc, target=[round(x, 4) for x in tgt], lens=lens, fstop=fs, focus=foc)

    def moving(k):
        return her_objs(), [], True
    GROUPS = lambda: dict(her=her_objs, hands=lambda: [o for o in her_objs() if o.name.startswith('g_hand')])
for o in list(bpy.data.objects):                     # one camera: the set's own default goes
    if o.type == 'CAMERA' and o != cam: bpy.data.objects.remove(o, do_unlink=True)
bpy.context.scene.camera = cam
for o in bpy.data.objects:
    if o.name == 'fb' or o.name.startswith('fb.'): o.visible_camera = False; o.visible_glossy = False
    if o.type == 'MESH' and any(ms.material is not None and 'velvet' in ms.material.name for ms in o.material_slots): o.visible_glossy = False

# ------------------------------------------------------------------------------------------------ render: the plate, then each state once
order = []
for i in pics:
    if keys[i] not in order: order.append(keys[i])
only = [x.strip() for x in str(A['only']).split(',') if x.strip()]
L = light_pos(); fe = max(1, int(A['feather'])); mg = A['margin'] * W / 1080
apply(PLATE); safe_log('plate', cam, {g: f() for g, f in GROUPS().items()})
tp = time.time(); plate, dtp = bl.render(f'{OUT}/s{SHOT}_plate', W, H_, int(A['spp']))
LOG['plate'] = dict(render_s=round(dtp, 1)); names = {k: 'p%03d' % min(i for i in pics if keys[i] == k) for k in order}
plate_pts = {}
for n_, k in enumerate(order):
    name = names[k]
    if only and name not in only and str(first) not in only: continue
    if k == PLATE:
        bl.save_png(f'{OUT}/{name}.png', post.finish(plate)); LOG['states'][name] = dict(key=repr(k), build_s=0, render_s=0, region=0.0, note='the plate'); continue
    # the box: what moves, in the plate's pose and in this one, and the shadows of both
    apply(PLATE); o0, ex0, sh0 = moving(k); p0 = points(o0); s0 = shadows(p0, L) if sh0 else np.zeros((0, 3))
    b = grow(box_of(cam, p0), box_of(cam, s0)) if len(p0) else None
    if ex0: b = grow(b, box_of(cam, np.array(ex0, float)))
    tbld = apply(k); o1, ex1, sh1 = moving(k); p1 = points(o1); s1 = shadows(p1, L) if sh1 else np.zeros((0, 3))
    b = grow(b, grow(box_of(cam, p1), box_of(cam, s1)))
    if b is None: b = [0, 0, 1, 1]
    box = [int(max(0, math.floor(b[0] - mg))), int(max(0, math.floor(b[1] - mg))), int(min(W, math.ceil(b[2] + mg))), int(min(H_, math.ceil(b[3] + mg)))]
    share = (box[2] - box[0]) * (box[3] - box[1]) / (W * H_)
    if n_ == 1 or k == order[-1]: safe_log(name, cam, {g: f() for g, f in GROUPS().items()})
    if share >= A['whole']:
        rgb, dt = bl.render(f'{OUT}/{name}', W, H_, int(A['spp'])); share = 1.0
    else:
        border = (box[0] / W, box[2] / W, 1 - box[3] / H_, 1 - box[1] / H_)
        reg, dt = bl.render(f'{OUT}/{name}_region', W, H_, int(A['spp']), border=border)
        x0, y0, x1, y1 = box; yy, xx = np.mgrid[y0:y1, x0:x1]
        dist = np.minimum(np.minimum(np.where(x0 > 0, xx - x0, 1e9), np.where(x1 < W, x1 - 1 - xx, 1e9)),
                          np.minimum(np.where(y0 > 0, yy - y0, 1e9), np.where(y1 < H_, y1 - 1 - yy, 1e9))).astype(np.float32)
        wgt = np.clip((dist + .5) / fe, 0, 1)[..., None]; comp = plate.copy()
        comp[y0:y1, x0:x1] = reg[y0:y1, x0:x1] * wgt + plate[y0:y1, x0:x1] * (1 - wgt)
        bl.save_png(f'{OUT}/{name}.png', post.finish(comp))
        for ext in ('_region.png', '_region.npz'):
            try: os.remove(f'{OUT}/{name}{ext}')
            except OSError: pass
    LOG['states'][name] = dict(key=repr(k), build_s=round(tbld, 1), render_s=round(dt, 1), region=round(share, 3), box=box)
    bl.log(f'STATE {name} {k}: build {tbld:.1f}s render {dt:.1f}s region {share:.2f} box {box}')
LOG['pictures'] = [dict(i=i, t=round(tpic(i), 3), file=names[keys[i]] + '.png', state=repr(keys[i])) for i in pics]
json.dump(LOG, open(f'{OUT}/shot{SHOT}.json', 'w'), indent=1, default=str)
bl.log('DONE shot', SHOT, 'states', len(order))
