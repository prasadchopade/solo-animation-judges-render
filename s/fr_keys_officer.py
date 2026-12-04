# THE FRIDAY ROBBER, P3: the officer builder's keys, low-res stills that fix the cameras and poses for P4/P5.
#   set=steps  SB  the steps at dusk: his boots on the bottom step, checking his watch (shot 26)
#              SM  the steps at dusk, three-quarter: he sits in his dent holding his full, cold mug (shot 27)
#   set=door   DR2_a/b/c  her door, a two-shot: she opens it, he aims the banana; she teases, it comes down a little; down, quiet (29, 31, 33)
#              DG_a/b     her close at the door: the real laugh, both hands up; the proud sniff, chin up (30, 34)
#              DO         his close at the door, "I know.": his face sheet's lens (138) and camera height (level with his face, +.06 of his units) (32)
# The film's floor (calm boards, plain apron); every key thing inside the safe zone (x <= 950, 269 <= y <= 1536 of 1080 x 1920; logged as SAFE).
# CAMS below are the cameras, in the stage's units, for P4/P5: (location, target, lens, f-stop, focus). People and sets: PLACE.
import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, bpy, math
from mathutils import Matrix, Vector
from jl import bl, sdf as S, mats as M
from d1 import officer as O, officer_head as OH, gran, gran_head as GH, gran_body as GB, props as P, flats as F, theatre as T
A = bl.args(set='steps', keys='SB,SM', w=540, h=960, spp=28, name='fr_keys', detail=.8, fur=.7, foot=14.0, gmask='bandit')   # gmask: her mask at her door (HQ: 'none')
R = math.radians; W, H = int(A['w']), int(A['h'])
OUT = 'out/' + A['name']; os.makedirs(OUT, exist_ok=True)
YS = (.30 - 1.32 - .015) + .55                       # the steps slid up to the bank's front (P1's bank_steps, P2's steam shot)
SAFE_C = (237 / 540, 451 / 960)                      # the middle of the safe zone, as a fraction of the frame

# where people and sets stand (stage units). Him: root, yaw (deg), scale O.SC. Her: root, yaw.
PLACE = dict(
    steps=(0, YS, 0),
    SB_him=((-1.02, -.86, .25), 5.0),                # on the bottom step, left of his dent, three-quarters to us
    door_y=.40, door_open=96.0,                      # her door's face, how far its leaf swings in
    DR2_him=((1.20, -.50, 0.0), -69.6),               # outside, side-on, the banana at her (his aim: 29 deg in front of his right side)
    DR2_her=((.0, .52, .20), 25.0),                  # in her doorway, on the hall floor (the threshold's height), turned to him
)


def aim(cam, subj, want, lens):
    """The target that puts subj at want (fractions of the frame, from the top left) for a camera at cam."""
    cam, subj = np.asarray(cam, float), np.asarray(subj, float); T_ = subj.copy(); fpx = W * lens / 24
    for _ in range(40):
        f = T_ - cam; f /= np.linalg.norm(f); r = np.cross(f, (0, 0, 1.0)); r /= np.linalg.norm(r); u = np.cross(r, f)
        d = subj - cam; z = d @ f; px = W / 2 + fpx * (d @ r) / z; py = H / 2 - fpx * (d @ u) / z
        T_ = T_ + r * (px - want[0] * W) * z / fpx - u * (py - want[1] * H) * z / fpx
    return tuple(T_)


# ------------------------------------------------------------------------------------------------ the cameras (P4/P5 reuse these)
SEAT_W = np.array(O.DENT) + np.array([0, YS, 0])     # his dent, on the stage
CAMS = {}
CAMS['SB'] = ((.55, -5.15, .95), None, 46.0, 5.6, (-1.02, -.86, 1.0))
CAMS['SM'] = ((.95, -3.55, 1.12), None, 44.0, 4.0, tuple(SEAT_W + [0, -.35, .55]))
CAMS['DR2'] = ((-2.15, -3.40, 1.70), None, 38.0, 5.6, (.55, .05, 1.85))
CAMS['DG'] = ((1.15, -1.85, 1.66), None, 46.0, 2.8, (.0, .44, 1.68))
CAMS['DO'] = None                                    # set from his head once he's built (lens 138, his eye height, 6.8 = 11 x O.SC away)
SUBJ = dict(SB=((-1.02, -.86, 1.42), SAFE_C), SM=(tuple(SEAT_W + [0, -.36, .62]), SAFE_C), DR2=((.58, .02, 1.80), SAFE_C), DG=((.0, .48, 1.52), SAFE_C))
for k, (subj, want) in SUBJ.items():
    loc, _, lens, fs, foc = CAMS[k]; CAMS[k] = (loc, aim(loc, subj, want, lens), lens, fs, foc)

# ------------------------------------------------------------------------------------------------ the set
bl.reset(); bpy.context.scene.render.use_persistent_data = True
tm = T.build(T.materials(), foot_power=A['foot'], boards='calm', apron='plain')
pm = P.materials(tm)
GH.OPTS.update(brows='arch', fins=True, seat=False)   # her approved look (frame 0)
if A['set'] == 'steps':
    bank, binfo = F.bank(pm, tm, y=.30)
    st = F.steps(pm); st.location = PLACE['steps']
else:
    dy = PLACE['door_y']; door = F.front_door(pm, tm, y=dy); bpy.context.view_layer.update()
    hinge = Matrix.Translation((-.62, dy + .018, 0)) @ Matrix.Rotation(R(PLACE['door_open']), 4, 'Z') @ Matrix.Translation((.62, -(dy + .018), 0))
    for o in list(bpy.data.objects):                 # the leaf and all that's on it swing in on the left-hand hinge
        if o.name.startswith(('door_leaf', 'door_panel', 'door_rail', 'door_mount', 'door_knocker', 'door_letterbox', 'door_slot', 'door_knob')):
            o.matrix_world = hinge @ o.matrix_world
    wallp = M.plain('hall_wall', S.srgb('#5b3b2c'), .8, bump_s=.2, scale=4); flo = M.wood('hall_floor', scale=1.4, axis='Y')
    bl.bevel_box('hall_floor', (2.4, 2.0, .2), flo, .01, 2, loc=(0, dy + 1.02, .10))
    bl.bevel_box('hall_back', (2.4, .1, 3.2), wallp, .01, 2, loc=(0, dy + 2.0, 1.6))
    for s_ in (-1, 1): bl.bevel_box('hall_side', (.1, 2.0, 3.2), wallp, .01, 2, loc=(s_ * 1.2, dy + 1.02, 1.6))
    bl.bevel_box('hall_ceil', (2.4, 2.0, .1), wallp, .01, 2, loc=(0, dy + 1.02, 3.05))
    bl.bevel_box('hall_runner', (.70, 1.7, .012), M.plain('hall_rug', S.srgb('#7a2e22'), .9, sheen=.4, bump_s=.4, scale=9), .004, 1, loc=(.05, dy + 1.05, .206))


# ------------------------------------------------------------------------------------------------ the people
def built(fn):
    before = set(o.name for o in bpy.data.objects); out = fn(); bpy.context.view_layer.update()
    return out, [o for o in bpy.data.objects if o.name not in before]


def him_stand(E, pose, outfit, cap, headrot, at, yaw, cap_tip=0.0):
    def f():
        root, info = O.build(E, outfit=outfit, cap=cap, mask='bandit', pose=pose, detail=A['detail'], fur=A['fur'], headrot=headrot, pm=pm, cap_tip=cap_tip)
        root.location = at; root.rotation_euler = (0, 0, R(yaw)); root.scale = (O.SC,) * 3; return root, info
    return built(f)


def him_sit(E, pose, headrot=None, steam_k=0.0):
    def f():
        root, info = O.sit(E, pose=pose, outfit='duty', cap=True, headrot=headrot, steam_k=steam_k, detail=A['detail'], fur=A['fur'], pm=pm)
        root.parent = st; return root, info
    return built(f)


HM = None
REST_L = ((.385, .07, .745), (.37, .01, .535), 'rest', (0, -.12, -1), (-1, .15, 0))


def her(face, pose, at, yaw, arms=None):
    global HM
    HM = HM or GB.materials()

    def f():
        root, info = GB.build(GH.expr(face), pose, mask=A['gmask'], detail=A['detail'], fur=A['fur'], headrot=GH.POSE[face], m=HM, arms=arms)
        root.location = at; root.rotation_euler = (0, 0, R(yaw)); return root, info
    out = built(f)
    for o in out[1]:                                  # three-quarters to us: thin glass, so both eyes read (frame 0's rule)
        if o.name.startswith('g_lensM'): o.hide_render = True
        if o.name.startswith('g_lensT'): o.hide_render = False
    return out


# ------------------------------------------------------------------------------------------------ light
def clear_lights():
    for o in list(bpy.data.objects):
        if o.type == 'LIGHT': bpy.data.objects.remove(o, do_unlink=True)


def dusk(face):
    """The steps at dusk: the stage's light lower and warmer, a low sun raking from the left, the sky's blue from the right."""
    clear_lights(); c = tuple(np.array(face) + [0, 0, -.5]); bl.world((.020, .026, .050), .34)
    bl.light('SPOT', (-1.6, -9.8, 6.2), c, 3400, bl.kelvin(3200), .25, spot=40, blend=.4, name='follow')
    bl.light('SPOT', (-5.2, -2.6, 1.15), c, 2600, bl.kelvin(2300), .30, spot=34, blend=.6, name='low_sun')
    bl.light('SPOT', (-.2, -.9, 5.6), (-.1, 2.75, 1.5), 300, (1, .42, .30), .5, spot=58, blend=1.0, name='glow_curtain')
    bl.light('AREA', (3.4, -3.8, 3.2), c, 120, bl.kelvin(9500), 2.0, name='sky_fill')
    bl.light('AREA', (2.4, 1.6, 3.4), tuple(face), 160, bl.kelvin(6500), 1.0, name='rim_cool')
    bl.light('SPOT', tuple(np.array(face) + [-1.3, -2.6, 1.4]), tuple(face), 380, bl.kelvin(3000), .12, spot=11, blend=.6, name='face_key')


def day_door(faces, hall=True):
    """At her door: the stage's warm follow spot, a key on each face, her hall's warm lamp behind her."""
    clear_lights(); bl.world((.030, .030, .045), .40); mid = tuple(np.mean(np.array(faces), 0) + [0, 0, -.6])
    bl.light('SPOT', (-1.6, -9.8, 6.2), mid, 4600, bl.kelvin(4300), .16, spot=24, blend=.35, name='follow')
    bl.light('SPOT', (-.2, -.9, 5.6), (-.1, 2.75, 1.5), 300, (1, .50, .42), .5, spot=58, blend=1.0, name='glow_curtain')
    bl.light('AREA', (-3.0, -4.6, 2.6), mid, 70, bl.kelvin(4200), 1.4, name='side_fill')
    for i, fc in enumerate(faces):
        bl.light('SPOT', tuple(np.array(fc) + [-1.4, -3.2, 1.8]), tuple(fc), 700, bl.kelvin(4100), .14, spot=10, blend=.55, name='face_key%d' % i)
    if hall:
        bl.light('AREA', (.2, PLACE['door_y'] + 1.5, 2.7), (0, PLACE['door_y'] + .2, 1.5), 90, bl.kelvin(2600), .8, name='hall_lamp')


# ------------------------------------------------------------------------------------------------ the camera and the safe-zone check
def camera(k, cam_t):
    for o in list(bpy.data.objects):
        if o.type == 'CAMERA': bpy.data.objects.remove(o, do_unlink=True)
    loc, tgt, lens, fs, foc = cam_t; bl.log(f'CAM {k}: loc {np.round(loc, 3).tolist()} target {np.round(tgt, 3).tolist()} lens {lens} f/{fs} focus {np.round(foc, 3).tolist()}')
    return bl.camera(tuple(loc), tuple(tgt), lens, fstop=fs, focus=tuple(foc))


def safe(tag, cam, groups):
    """Each group's box in the 1080 x 1920 frame (all its points, hidden or not), against the safe zone."""
    from bpy_extras.object_utils import world_to_camera_view
    sc = bpy.context.scene; sc.render.resolution_x, sc.render.resolution_y = 1080, 1920; bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get(); bad = 0
    for g, objs in groups.items():
        pts = []
        for o in objs:
            if o.hide_render or o.type not in ('MESH', 'CURVES'): continue
            if o.type == 'MESH':
                ev = o.evaluated_get(dg); me = ev.to_mesh(); n = len(me.vertices)
                if n:
                    co = np.empty(n * 3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)[::max(1, n // 300)]
                    mw = np.array(o.matrix_world); pts += list(co @ mw[:3, :3].T + mw[:3, 3])
                ev.to_mesh_clear()
            else:
                pts += [np.array(o.matrix_world @ Vector(c)) for c in o.bound_box]
        if not pts: continue
        q = [world_to_camera_view(sc, cam, Vector([float(v) for v in p])) for p in pts]
        xs = [c.x * 1080 for c in q]; ys = [(1 - c.y) * 1920 for c in q]; b = (min(xs), min(ys), max(xs), max(ys))
        out = [w for w, c in (('right', b[2] > 950), ('top', b[1] < 269), ('bottom', b[3] > 1536), ('left', b[0] < 0)) if c]; bad += bool(out)
        bl.log(f'SAFE {tag} {g}: x {b[0]:.0f}..{b[2]:.0f} y {b[1]:.0f}..{b[3]:.0f}', 'OUTSIDE ' + ','.join(out) if out else 'inside')
    bl.log(f'SAFE {tag}: {bad} outside')


def pick(objs, *pre, skip=()):
    return [o for o in objs if o.name.startswith(pre) and not o.name.startswith(skip)]


def show(*sets):
    keep = set(o.name for s_ in sets for o in s_)
    for s_ in ALL:
        for o in s_: o.hide_render = o.name not in keep or bool(o.get('_hid', 0))


def remember(objs):
    for o in objs: o['_hid'] = int(o.hide_render)
    ALL.append(objs); return objs


def head_at(info):
    return np.array(info['head'].matrix_world.translation)


ALL = []
KEYS = [k.strip() for k in str(A['keys']).split(',') if k.strip()]


def render(k, cam_t, groups):
    cam = camera(k, cam_t)
    try: safe(k, cam, groups)
    except Exception as ex: bl.log('SAFE check failed:', repr(ex))
    bl.render(f'{OUT}/{k}', W, H, int(A['spp']))


if A['set'] == 'steps':
    if 'SB' in KEYS:                                  # his full mug where she left it, in his dent, no steam; him arriving
        mg = P.mug(pm, 'mug_his', tea=True, seed=1, **P.HIS); z_, sx_, sy_, _g = P.seat_on(F.steps_sdf()[0], -.44, .30, P.HIS['r'] * .955 - .004, sink=.010)
        P.place_mug(mg, -.44, .30 + YS, z_, sx_, sy_, 140)
        (rt, inf), ob = him_stand(OH.expr('watch'), dict(l='watch', r='hang'), 'duty', True, OH.POSE['watch'], PLACE['SB_him'][0], PLACE['SB_him'][1], cap_tip=.10)
        remember(ob + [mg] + list(mg.children_recursive)); show(ALL[-1])
        dusk(head_at(inf))
        render('SB', CAMS['SB'], dict(him=pick(ob, 'o_'), boots=pick(ob, 'o_boot', 'o_sole'), watch=pick(ob, 'o_watch', 'o_dial'), mug=list(mg.children_recursive)))
    if 'SM' in KEYS:
        (rt, inf), ob = him_sit(OH.expr('mug'), 'sit_hold', steam_k=0.0)
        remember(ob); show(ob); dusk(head_at(inf))
        render('SM', CAMS['SM'], dict(him=pick(ob, 'o_'), mug=pick(ob, 'o_sitmug')))
else:
    built_her, built_him = {}, {}
    DR = dict(DR2_a=('voice', 'pistol', (-4, -6, -34), 'oh', 'stand'), DR2_b=('halflaugh', 'pistol_low', (2, -4, -30), 'tease', 'stand'),
              DR2_c=('scold', 'pistol_down', (8, -2, -30), 'moved', 'stand'))
    for k in KEYS:
        if k.startswith('DR2'):
            hf, hp, hr, gf, gp = DR[k]
            (rt, inf), ob = him_stand(OH.expr(hf), dict(l='hang', r=hp), 'off', False, hr, *PLACE['DR2_him'])
            (grt, ginf), gob = her(gf, gp, *PLACE['DR2_her'], arms={'bag': None, 'l': REST_L})
            remember(ob); remember(gob); show(ob, gob); day_door([head_at(inf), head_at(ginf)])
            render(k, CAMS['DR2'], dict(him=pick(ob, 'o_'), banana=pick(ob, 'o_banana'), her=pick(gob, 'g_', 'gran')))
        elif k.startswith('DG'):
            face, pose = ('laugh', 'laugh') if k == 'DG_a' else ('sniff', 'stand')
            (grt, ginf), gob = her(face, pose, *PLACE['DR2_her'], arms=None if pose == 'laugh' else {'bag': None, 'l': REST_L})
            remember(gob); show(gob); hf = head_at(ginf); day_door([hf])
            render(k, CAMS['DG'], dict(her=pick(gob, 'g_', 'gran'), hands=pick(gob, 'g_hand', 'gran_hand')))
        elif k == 'DO':                               # his close: the face sheet's lens and height, from where she stands
            (rt, inf), ob = him_stand(OH.expr('iknow'), dict(l='hang', r='pistol_down'), 'off', False, (6, 4, -12), PLACE['DR2_him'][0], -110.0)   # turned to her
            remember(ob); show(ob); bpy.context.view_layer.update()
            hc = head_at(inf); her_face = np.array(PLACE['DR2_her'][0]) + [0, 0, 1.50]
            dvec = her_face - hc; dvec[2] = 0; dvec /= np.linalg.norm(dvec)
            eye = hc + np.array([0, 0, .06 * O.SC]); loc = eye + dvec * 11 * O.SC
            CAMS['DO'] = (tuple(loc), aim(loc, hc, SAFE_C, 138.0), 138.0, 1.6, tuple(hc - dvec * .45 * O.SC))   # his face in the safe zone's middle
            mine = set(o.name for o in ob)            # from where she stands: only he is seen; behind him, the stage's red velvet (his face sheet's)
            for o in bpy.data.objects:
                if o.name not in mine and o.type in ('MESH', 'CURVES', 'CURVE', 'SURFACE', 'FONT'): o.visible_camera = False   # (the flats are curves)
            cv = T.velvet_curtain('do_back', -2.2, 2.2, 0.0, -.5, 4.6, 6.5, .17, tm['velvet'], 4, nx=360, hem=.05)
            back = hc - dvec * 3.2; back[2] = 0; cv.matrix_world = Matrix.Translation(back.tolist()) @ Matrix.Rotation(math.atan2(-dvec[0], dvec[1]) + math.pi, 4, 'Z')
            day_door([hc], hall=False)
            bl.light('SPOT', tuple(back + [0, 0, 5.0] + dvec * 1.2), tuple(back + [0, 0, 2.0]), 260, (1, .50, .42), .5, spot=58, blend=1.0, name='glow_back')
            bl.light('AREA', tuple(hc + dvec * 1.6 + [0, 0, .5]), tuple(hc), 160, bl.kelvin(2700), 1.0, name='hall_spill')   # her hall's warm light on his face
            render('DO', CAMS['DO'], dict(him=pick(ob, 'o_'), head=pick(ob, 'o_head', 'o_hair', 'o_mask', 'o_knot', 'o_eye')))
bl.log('CAMS ' + repr({k: (tuple(np.round(v[0], 3)), tuple(np.round(v[1], 3)), v[2], v[3], tuple(np.round(v[4], 3))) for k, v in CAMS.items() if v}))
