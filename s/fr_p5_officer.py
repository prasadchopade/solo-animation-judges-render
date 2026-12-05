# THE FRIDAY ROBBER, P5: the officer builder's shots. Pictures on twos (picture i at t = shot start + i/15), each a pure function
# of i. P4's method: one plate per shot (a whole picture), then each distinct state once, only what moves (a box round what differs
# from the plate, grown to take in the shadows it throws), laid over the plate with a feathered edge, finished like frame 0.
# Puppets are built once per run; what changes is swapped in: his arms (built pose by pose and kept), his heads (one per face and
# mouth, kept), her partial rebuilds (gran_body's reuse), the door's swing, transforms. Held states are listed, not rendered.
#   set=door   s13b s29 s30 s31 s32 s33 s34 s35       set=steps  s26 s27
import sys, os, json, time, math; sys.path.insert(0, os.getcwd())
import numpy as np, bpy
from mathutils import Matrix, Vector, Euler
from jl import bl, sdf as S, mats as M, post, hand as H
from d1 import officer as O, officer_head as OH, gran_head as GH, gran_body as GB, gran_moves as MV, props as P, flats as F, theatre as T
A = bl.args(set='door', shots='s29', w=1080, h=1920, spp=48, detail=1.0, fur=1.0, name='p5', margin=36, feather=16, whole=.80, foot=14.0, only='')
R = math.radians; W, H_ = int(A['w']), int(A['h'])
SAFE_C = (237 / 540, 451 / 960)
SHOTS = [s.strip() for s in str(A['shots']).split(',') if s.strip()]
START = dict(s13b=20.90, s26=39.13, s27=41.43, s29=45.03, s30=46.35, s31=47.76, s32=49.36, s33=50.40, s34=51.85, s35=53.45)
END = dict(s13b=23.24, s26=41.43, s27=44.23, s29=46.35, s30=47.76, s31=49.36, s32=50.40, s33=51.85, s34=53.45, s35=55.45)
NPIC = {k: int(math.floor((END[k] - START[k]) * 15 - 1e-6)) + 1 for k in START}
# mouths from the takes' loudness (RMS over 1/15 s round each picture, a frame ahead), worked out from voice_locked/ (not in the cloud):
# 0 shut, 1 a little, 2 open, 3 wide
MOUTH = dict(s29=[0, 2, 1, 2, 3, 3, 0, 0, 2, 2, 3, 3, 1, 1, 0, 0, 0, 0, 0, 0],
             s31=[0, 1, 1, 0, 1, 2, 2, 1, 1, 2, 1, 1, 1, 2, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
             s32=[3, 3, 3, 3, 3, 3, 3, 2, 0, 0, 0, 0, 0, 0, 0, 0],
             s33=[1, 3, 3, 3, 1, 2, 2, 2, 3, 3, 2, 2, 2, 1, 1, 0, 0, 0, 0, 0, 0, 0],
             s34=[3, 2, 3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 3, 3, 3, 3, 3, 1, 0, 0, 0, 0, 0])
LOUD30 = [-17, -39, -81, -83, -55, -30, -19, -43, -18, -27, -18, -20, -21, -17, -44, -32, -29, -34, -77, -89, -95, -99]
HIS_SHAPE = {0: dict(open=0.0), 1: dict(open=.20, purse=.62), 2: dict(open=.38, purse=.45, wide=-.18), 3: dict(open=.58, purse=.28, wide=-.05, teeth=1)}
OPEN = {0: dict(open=0.0), 1: dict(open=.18), 2: dict(open=.36, wide=-.05), 3: dict(open=.55, wide=.05)}   # his own mouth (not her voice): no purse
HER_OPEN = {0: 0.0, 1: .16, 2: .32, 3: .50}
OUTROOT = 'out/' + A['name']
LOG = {}


def aim(cam, subj, want, lens, w=None, h=None):
    w = w or W; h = h or H_; cam, subj = np.asarray(cam, float), np.asarray(subj, float); T_ = subj.copy(); fpx = w * lens / 24
    for _ in range(40):
        f = T_ - cam; f /= np.linalg.norm(f); r = np.cross(f, (0, 0, 1.0)); r /= np.linalg.norm(r); u = np.cross(r, f)
        d = subj - cam; z = d @ f; px = w / 2 + fpx * (d @ r) / z; py = h / 2 - fpx * (d @ u) / z
        T_ = T_ + r * (px - want[0] * w) * z / fpx - u * (py - want[1] * h) * z / fpx
    return tuple(T_)


# ------------------------------------------------------------------------------------------------ the sets
bl.reset(); bpy.context.scene.render.use_persistent_data = True
tm = T.build(T.materials(), foot_power=A['foot'], boards='calm', apron='plain')
pm = P.materials(tm)
GH.OPTS.update(brows='arch', fins=True, seat=False)
DOOR_Y = .40; YS = (.30 - 1.32 - .015) + .55; LEAF = []; HOLE = []
PLANES = [(2, 0.0, lambda p: True)]
if A['set'] == 'door':
    F.front_door(pm, tm, y=DOOR_Y); bpy.context.view_layer.update()
    LEAF = [(o, o.matrix_world.copy()) for o in bpy.data.objects
            if o.name.startswith(('door_leaf', 'door_panel', 'door_rail', 'door_mount', 'door_knocker', 'door_letterbox', 'door_slot', 'door_knob'))]
    wallp = M.plain('hall_wall', S.srgb('#5b3b2c'), .8, bump_s=.2, scale=4); flo = M.wood('hall_floor', scale=1.4, axis='Y')
    bl.bevel_box('hall_floor', (2.4, 2.0, .2), flo, .01, 2, loc=(0, DOOR_Y + 1.02, .10))
    bl.bevel_box('hall_back', (2.4, .1, 3.2), wallp, .01, 2, loc=(0, DOOR_Y + 2.0, 1.6))
    for s_ in (-1, 1): bl.bevel_box('hall_side', (.1, 2.0, 3.2), wallp, .01, 2, loc=(s_ * 1.2, DOOR_Y + 1.02, 1.6))
    bl.bevel_box('hall_ceil', (2.4, 2.0, .1), wallp, .01, 2, loc=(0, DOOR_Y + 1.02, 3.05))
    bl.bevel_box('hall_runner', (.70, 1.7, .012), M.plain('hall_rug', S.srgb('#7a2e22'), .9, sheen=.4, bump_s=.4, scale=9), .004, 1, loc=(.05, DOOR_Y + 1.05, .206))
    HOLE = [(-.64, DOOR_Y, .2), (.64, DOOR_Y, .2), (-.64, DOOR_Y, 2.82), (.64, DOOR_Y, 2.82), (-1.48, DOOR_Y, 1.3), (-.98, DOOR_Y, 2.3)]
    PLANES = [(2, 0.0, lambda p: p[1] < DOOR_Y), (2, .2, lambda p: p[1] >= DOOR_Y and abs(p[0]) < 1.2), (1, DOOR_Y - .01, lambda p: abs(p[0]) < 1.7 and p[2] < 3.7),
              (1, DOOR_Y + 1.95, lambda p: abs(p[0]) < 1.2), (0, -1.15, lambda p: DOOR_Y < p[1] < DOOR_Y + 2), (0, 1.15, lambda p: DOOR_Y < p[1] < DOOR_Y + 2)]
else:
    bank, binfo = F.bank(pm, tm, y=.30)
    st = F.steps(pm); st.location = (0, YS, 0)
    PLANES = [(2, 0.0, lambda p: True), (1, .29, lambda p: abs(p[0]) < 2.5), (2, .75, lambda p: -.5 < p[1] < .3 and abs(p[0]) < 1.35), (2, .50, lambda p: -.7 < p[1] < -.37), (2, .25, lambda p: -1.04 < p[1] < -.7)]


def set_door(ang):
    hinge = Matrix.Translation((-.62, DOOR_Y + .018, 0)) @ Matrix.Rotation(R(ang), 4, 'Z') @ Matrix.Translation((.62, -(DOOR_Y + .018), 0))
    for o, m0 in LEAF: o.matrix_world = hinge @ m0


# ------------------------------------------------------------------------------------------------ her
HM = None; HERB = {}


def her_build(E, pose, headrot, arms, at, yaw=25.0, up=0.0, neck=0.0, mask='none'):
    global HM
    HM = HM or GB.materials(); t = time.time()
    root, info = GB.build(E, pose, mask=mask, detail=A['detail'], fur=A['fur'], headrot=headrot, m=HM, arms=arms, neck_off=(0, 0, neck), reuse=HERB.get('info'))
    root.location = at; root.rotation_euler = (0, 0, R(yaw)); info['up'].location.z += up
    HERB['info'] = info
    for o in bpy.data.objects:
        if o.name.startswith('g_lensM'): o.hide_render = True
        if o.name.startswith('g_lensT'): o.hide_render = False
    bpy.context.view_layer.update(); return time.time() - t


def her_objs():
    return [o for o in HERB['info']['root'].children_recursive if o.type in ('MESH', 'CURVES')] if HERB else []


def her_head_objs():
    hr = HERB['info']['head']; return [o for o in [hr] + list(hr.children_recursive) if o.type in ('MESH', 'CURVES')]


HIDDEN = {}


def her_hide(flag):
    if flag:
        for o in her_objs(): HIDDEN[o.name] = o.hide_render; o.hide_render = True
    else:
        for o in her_objs(): o.hide_render = HIDDEN.get(o.name, False)


REST_R = ((-.385, .07, .745), (-.37, .01, .535), 'rest', (0, -.12, -1), (1, .15, 0))
REST_L = ((.385, .07, .745), (.37, .01, .535), 'rest', (0, -.12, -1), (-1, .15, 0))
LAUGH_R = GB.POSES['laugh']['r']; LAUGH_L = GB.POSES['laugh']['l']
REST_ARMS = {'bag': None, 'r': REST_R, 'l': REST_L}
HER_AT = (0.0, .52, .20)


def arm_lerp(a, b, e):
    el = tuple(np.array(a[0]) + (np.array(b[0]) - np.array(a[0])) * e); wr = tuple(np.array(a[1]) + (np.array(b[1]) - np.array(a[1])) * e)
    hp = MV.hblend(a[2], b[2], e) if 0 < e < 1 else (a[2] if e <= 0 else b[2])
    fy = tuple(MV.unit(np.array(a[3]) + (np.array(b[3]) - np.array(a[3])) * e)); fc = tuple(MV.unit(np.array(a[4]) + (np.array(b[4]) - np.array(a[4])) * e))
    return (el, wr, hp, fy, fc)


# ------------------------------------------------------------------------------------------------ him: built once, arms and heads swapped
class Him:
    def __init__(self, outfit, cap, E0, head0, at, yaw, headrot, whistle=False):
        t = time.time()
        self.outfit, self.cap = outfit, cap
        self.root, self.info = O.build(E0, outfit=outfit, cap=cap, mask='bandit', pose=dict(l='none', r='none'), detail=A['detail'], fur=A['fur'],
                                       headrot=headrot, pm=pm, whistle=whistle)
        self.m = self.info['m']; self.neck = self.info['head'].parent; self.d = 1 / A['detail']
        self.root.location = at; self.root.rotation_euler = (0, 0, R(yaw)); self.root.scale = (O.SC,) * 3
        self.heads = {head0: (self.info['head'], [], None)}; self.arms = {}; self.mask_src = self.info['head']
        h0 = self.info['head']; self.base = [o for o in self.root.children_recursive if o not in [h0] + list(h0.children_recursive)]
        self.shown = {}; self.build_s = time.time() - t; bpy.context.view_layer.update()

    def keep(self, o): o.parent = self.root; return o

    # --- heads: key (face, mouth, 'm' masked | 'up' mask pushed up)
    def head(self, key):
        if key in self.heads: return 0.0
        t = time.time(); face, s, mk = key
        kw = dict(HIS_SHAPE[s] if face == 'voice' else OPEN[s])
        if s and face != 'voice': kw['press'] = 0.0
        E = OH.expr(face, **kw)
        if mk == 'm':
            hr = O.swap_head(self.info, E, cap=self.cap, mask='bandit', fur=A['fur'], detail=A['detail']); self.heads[key] = (hr, [], None)
        else:                                                           # his own face; the mask he knitted pushed up onto his forehead
            hr = O.swap_head(self.info, E, cap=self.cap, mask=None, fur=A['fur'], detail=A['detail']); cps = []
            for o in self.mask_src.children:
                if o.name.startswith(('o_mask', 'o_knot', 'o_rung', 'o_tie', 'o_tail')):
                    c = o.copy(); bpy.context.collection.objects.link(c); c.parent = hr; c.matrix_basis = o.matrix_basis.copy(); cps.append((c, o.matrix_basis.copy()))
            self.heads[key] = (hr, cps, None)
        bpy.context.view_layer.update(); return time.time() - t

    def mask_up(self, key, m):
        hr, cps, _ = self.heads[key]
        piv = Matrix.Translation((0, .10, -.05)) @ Matrix.Rotation(R(-17 * m), 4, 'X') @ Matrix.Translation((0, -.10, .05))
        lift = Matrix.Translation((0, -.03 * m, .02 * m))                 # and a little off the skin as it rides up
        for c, b0 in cps: c.matrix_basis = lift @ piv @ b0

    def head_objs(self, key=None):
        out = []
        for k, (hr, cps, _) in self.heads.items():
            if key is None or k == key: out += [o for o in [hr] + list(hr.children_recursive) if o.type in ('MESH', 'CURVES')]
        return out

    # --- arms: key (side, kind, value)
    def arm(self, key):
        if key in self.arms: return 0.0
        t = time.time(); side, kind, v = key; before = set(bpy.data.objects.keys())
        m, d, keep = self.m, self.d, self.keep
        glove, banana, hk = False, False, 'hang'
        if kind == 'hang':
            pts = [np.array(p, float) for p in O.arm_path(side, 'hang')]; frm = pts[-1] - pts[-2]; frm /= np.linalg.norm(frm)
            Y, fc = frm + np.array([0, -.06, 0]), np.array([-side * 1.0, .30, 0])
        elif kind == 'pistol':                                          # v: degrees the banana arm is lowered from level
            A_ = np.array([side * .86, -.48, 0.0]); A_ /= np.linalg.norm(A_); c_, s_ = math.cos(R(10)), math.sin(R(10)); zz = np.array([0, 0, 1.0])
            Yh = c_ * A_ - s_ * zz; Xh = -c_ * zz - s_ * A_; Zh = np.cross(Xh, Yh)
            sh = O.SH * [side, 1, 1]; pts = [np.array(p, float) for p in O.arm_path(side, 'pistol')]
            if v: Rd = O.drop_rot(side, v); pts = [sh] + [sh + Rd @ (p - sh) for p in pts[1:]]; Yh, Zh = Rd @ Yh, Rd @ Zh
            Y, fc, hk, banana = Yh, -Zh, 'pistol', True
        elif kind == 'watch':                                           # v: 0 hanging .. 1 the watch up to his eyes
            a_ = [np.array(p, float) for p in O.arm_path(side, 'hang')]; b_ = [np.array(p, float) for p in O.arm_path(side, 'watch')]
            pts = [a + (b - a) * v for a, b in zip(a_, b_)]; frm = pts[-1] - pts[-2]; frm /= np.linalg.norm(frm)
            Y = frm + np.array([0, -.06 * (1 - v), -.12 * v]); fc = np.array([-side * 1.0, .30, 0]) * (1 - v) + np.array([0, .50, -.87]) * v
        elif kind == 'knock':                                           # v: 'back', 'ready', 'hit': a gloved fist at her door (ahead of him)
            wr = dict(back=(-.30 * -side, -.55, 2.20), ready=(-.25 * -side, -.72, 2.22), hit=(-.22 * -side, -.95, 2.18))[v]
            wr = np.array(wr, float); sh = O.SH * [side, 1, 1]; el = O._ik(sh, wr, O.LA, O.LB, (side * .9, .25, -.7))
            pts = [sh, sh + (el - sh) * .5, el, el + (wr - el) * .5, wr]; Y, fc, hk, glove = np.array([0, -1.0, .08]), np.array([-side * 1.0, 0, -.25]), 'cough', True
        elif kind == 'mask':                                            # v: (wrist, fingers) worked out by the scene: his hand at the mask
            wr, Yv = np.array(v[0], float), np.array(v[1], float); sh = O.SH * [side, 1, 1]; el = O._ik(sh, wr, O.LA, O.LB, (side * .9, -.2, -.6))
            pts = [sh, sh + (el - sh) * .5, el, el + (wr - el) * .5, wr]; Y, fc, hk = Yv, np.array([0, 1.0, 0]), 'rest'
        pts = [tuple(p) for p in pts]
        O.sleeve(keep, m, pts, side, m['navy'] if self.outfit == 'duty' else m['jumper'], d, .5, 'o_sleeve', knit=self.outfit == 'off')
        wr = np.array(pts[-1]); frm = wr - np.array(pts[-2]); frm /= np.linalg.norm(frm)
        if self.outfit == 'duty':
            keep(bl.lathe('o_cuff', [(.086, -.080), (.094, -.070), (.098, -.040), (.098, -.016), (.092, -.008), (.084, -.016), (.082, -.080)], m['shirt'], seg=48, loc=tuple(wr), R=S.frame(frm)))
        Mx = O.put_hand(keep, m, wr + frm * .03, Y, fc, hk, side > 0, d=d, fore=(wr, frm), glove=glove)
        if side > 0 and not glove: O.wristwatch(keep, m, Mx, wr, frm)
        if banana:
            ban = bl.empty('o_banana'); BOW = .15
            for i_, (V_, Q_, uv_, col_) in enumerate(P.banana_geo(bow=BOW, seed=5)):
                o_ = bl.make_mesh('o_banana' + ('_skin', '_stalk')[i_], V_, Q_, pm['banana'], cols=col_, uv=uv_); o_.parent = ban
            tg = .12; sl = BOW * 4 * (1 - 2 * tg) / .56
            tb = np.array([1.0, 0, sl]); tb /= np.linalg.norm(tb); nb_ = np.array([-sl, 0, 1.0]); nb_ /= np.linalg.norm(nb_)
            Rb = np.stack([[-1.0, 0, 0], [0, -1.0, 0], [0, 0, 1.0]], 1) @ np.stack([tb, nb_, np.cross(tb, nb_)], 0)
            g_b = np.array([(tg - .5) * .56, 0, BOW * (1 - (2 * tg - 1) ** 2)]); hs = .29; BS = 1.36
            ban.matrix_world = Mx @ Matrix.Translation((.06, .30, -.475)) @ Matrix(Rb.tolist()).to_4x4() @ Matrix.Scale(BS / hs, 4) @ Matrix.Translation((-g_b).tolist()); keep(ban)
        self.arms[key] = [bpy.data.objects[n] for n in bpy.data.objects.keys() if n not in before]
        bpy.context.view_layer.update(); return time.time() - t

    def arm_objs(self, key=None):
        out = []
        for k, objs in self.arms.items():
            if key is None or k == key: out += [o for o in objs if o.type in ('MESH', 'CURVES')]
        return out

    def show(self, on=True, arms=(), head=None, mask=0.0):
        for o in self.base: o.hide_render = not on
        for k, objs in self.arms.items():
            for o in objs: o.hide_render = not (on and k in arms)
        for k, (hr, cps, _) in self.heads.items():
            for o in [hr] + list(hr.children_recursive): o.hide_render = not (on and k == head)
        if on and head is not None and head[2] == 'up': self.mask_up(head, mask)
        bpy.context.view_layer.update()

    def objs(self):
        return [o for o in self.root.children_recursive if o.type in ('MESH', 'CURVES')]


# ------------------------------------------------------------------------------------------------ light, camera, boxes
def clear_lights():
    for o in list(bpy.data.objects):
        if o.type == 'LIGHT': bpy.data.objects.remove(o, do_unlink=True)


def door_lights(faces, hall=True):
    clear_lights(); bl.world((.030, .030, .045), .40); mid = tuple(np.mean(np.array(faces), 0) + [0, 0, -.6])
    bl.light('SPOT', (-1.6, -9.8, 6.2), mid, 4600, bl.kelvin(4300), .16, spot=24, blend=.35, name='follow')
    bl.light('SPOT', (-.2, -.9, 5.6), (-.1, 2.75, 1.5), 300, (1, .50, .42), .5, spot=58, blend=1.0, name='glow_curtain')
    bl.light('AREA', (-3.0, -4.6, 2.6), mid, 70, bl.kelvin(4200), 1.4, name='side_fill')
    for i, fc in enumerate(faces):
        bl.light('SPOT', tuple(np.array(fc) + [-1.4, -3.2, 1.8]), tuple(fc), 700, bl.kelvin(4100), .14, spot=10, blend=.55, name='face_key%d' % i)
    if hall: bl.light('AREA', (.2, DOOR_Y + 1.5, 2.7), (0, DOOR_Y + .2, 1.5), 90, bl.kelvin(2600), .8, name='hall_lamp')


def dusk_lights(face):
    clear_lights(); c = tuple(np.array(face) + [0, 0, -.5]); bl.world((.020, .026, .050), .34)
    bl.light('SPOT', (-1.6, -9.8, 6.2), c, 3000, bl.kelvin(3100), .25, spot=40, blend=.4, name='follow')
    bl.light('SPOT', (-5.2, -2.6, 1.15), c, 2400, bl.kelvin(2200), .30, spot=34, blend=.6, name='low_sun')
    bl.light('SPOT', (-.2, -.9, 5.6), (-.1, 2.75, 1.5), 260, (1, .42, .30), .5, spot=58, blend=1.0, name='glow_curtain')
    bl.light('AREA', (3.4, -3.8, 3.2), c, 110, bl.kelvin(9500), 2.0, name='sky_fill')
    bl.light('AREA', (2.4, 1.6, 3.4), tuple(face), 150, bl.kelvin(6500), 1.0, name='rim_cool')
    bl.light('SPOT', tuple(np.array(face) + [-1.3, -2.6, 1.4]), tuple(face), 340, bl.kelvin(3000), .12, spot=11, blend=.6, name='face_key')


CAM = {}


def set_camera(loc, tgt, lens, fstop, focus):
    for o in list(bpy.data.objects):
        if o.type == 'CAMERA': bpy.data.objects.remove(o, do_unlink=True)
    c = bl.camera(tuple(loc), tuple(tgt), lens, fstop=fstop, focus=tuple(focus)); bpy.context.scene.camera = c; CAM['c'] = c; bpy.context.view_layer.update()
    return dict(loc=[round(float(x), 4) for x in loc], target=[round(float(x), 4) for x in tgt], lens=lens, fstop=fstop, focus=[round(float(x), 4) for x in focus])


def light_pos():
    return [np.array(o.matrix_world.translation) for o in bpy.data.objects if o.type == 'LIGHT' and o.data.energy >= 80]


def project(pts, w, h):
    from bpy_extras.object_utils import world_to_camera_view
    sc = bpy.context.scene; sc.render.resolution_x, sc.render.resolution_y = w, h
    q = [world_to_camera_view(sc, CAM['c'], Vector([float(v) for v in p])) for p in pts]
    return np.array([[c.x * w, (1 - c.y) * h] for c in q if c.z > 0])


def points(objs, n=200):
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


def box_of(pts, w, h):
    if len(pts) == 0: return None
    q = project(pts, w, h)
    if len(q) == 0: return None
    return [q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()]


def grow(b, c):
    if b is None: return c
    if c is None: return b
    return [min(b[0], c[0]), min(b[1], c[1]), max(b[2], c[2]), max(b[3], c[3])]


def safe_log(tag, groups, w, h):
    for g, objs in groups.items():
        b = box_of(points(objs), w, h)
        if b is None: continue
        sx, sy = 1080 / w, 1920 / h; b = [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy]
        out = [k for k, c in (('right', b[2] > 950), ('top', b[1] < 269), ('bottom', b[3] > 1536), ('left', b[0] < 0)) if c]
        bl.log(f'SAFE {tag} {g}: x {b[0]:.0f}..{b[2]:.0f} y {b[1]:.0f}..{b[3]:.0f}', 'OUTSIDE ' + ','.join(out) if out else 'inside')


def run_shot(name, keys, plate, apply, moving, groups, push=None, rw=None, rh=None):
    """keys: picture i -> state key. apply(key) -> build seconds. moving(key) -> (objects, extra points, throws new shadows).
    push: i -> (zoom, cx, cy) for a 2D push (rendered at rw x rh, cropped to W x H)."""
    rw = rw or W; rh = rh or H_; out = f'{OUTROOT}/{name}'; os.makedirs(out, exist_ok=True)
    pics = sorted(keys); order = []
    for i in pics:
        if keys[i] not in order: order.append(keys[i])
    only = [x.strip() for x in str(A['only']).split(',') if x.strip()]
    names = {k: 'p%03d' % min(i for i in pics if keys[i] == k) for k in order}
    L = light_pos(); fe = max(1, int(A['feather'])); mg = A['margin'] * rw / 1080; lg = dict(states={}, pictures=[])
    tb = apply(plate); safe_log(name + ' plate', groups(), rw, rh)
    plate_rgb, dtp = bl.render(f'{out}/_plate', rw, rh, int(A['spp']), save_npz=False); lg['plate'] = dict(build_s=round(tb, 1), render_s=round(dtp, 1))
    comps = {}
    for n_, k in enumerate(order):
        nm = names[k]
        if only and nm not in only: continue
        if k == plate:
            comps[k] = plate_rgb; lg['states'][nm] = dict(key=repr(k), build_s=0, render_s=0, region=0.0, note='the plate'); continue
        apply(plate); o0, ex0, sh0 = moving(k); p0 = points(o0); b = grow(box_of(p0, rw, rh), box_of(shadows(p0, L), rw, rh) if sh0 else None)
        if ex0: b = grow(b, box_of(np.array(ex0, float), rw, rh))
        tbld = apply(k); o1, ex1, sh1 = moving(k); p1 = points(o1); b = grow(b, grow(box_of(p1, rw, rh), box_of(shadows(p1, L), rw, rh) if sh1 else None))
        if ex1: b = grow(b, box_of(np.array(ex1, float), rw, rh))
        if b is None: b = [0, 0, 2, 2]
        box = [int(max(0, math.floor(b[0] - mg))), int(max(0, math.floor(b[1] - mg))), int(min(rw, math.ceil(b[2] + mg))), int(min(rh, math.ceil(b[3] + mg)))]
        share = (box[2] - box[0]) * (box[3] - box[1]) / (rw * rh)
        if n_ in (1, len(order) - 1): safe_log(f'{name} {nm}', groups(), rw, rh)
        if share >= A['whole']:
            rgb, dt = bl.render(f'{out}/_s', rw, rh, int(A['spp']), save_npz=False); share = 1.0; comps[k] = rgb
        else:
            border = (box[0] / rw, box[2] / rw, 1 - box[3] / rh, 1 - box[1] / rh)
            reg, dt = bl.render(f'{out}/_s', rw, rh, int(A['spp']), border=border, save_npz=False)
            x0, y0, x1, y1 = box; yy, xx = np.mgrid[y0:y1, x0:x1]
            dist = np.minimum(np.minimum(np.where(x0 > 0, xx - x0, 1e9), np.where(x1 < rw, x1 - 1 - xx, 1e9)),
                              np.minimum(np.where(y0 > 0, yy - y0, 1e9), np.where(y1 < rh, y1 - 1 - yy, 1e9))).astype(np.float32)
            wgt = np.clip((dist + .5) / fe, 0, 1)[..., None]; comp = plate_rgb.copy()
            comp[y0:y1, x0:x1] = reg[y0:y1, x0:x1] * wgt + plate_rgb[y0:y1, x0:x1] * (1 - wgt); comps[k] = comp
        lg['states'][nm] = dict(key=repr(k), build_s=round(tbld, 1), render_s=round(dt, 1), region=round(share, 3), box=box)
        bl.log(f'STATE {name} {nm} {k}: build {tbld:.1f}s render {dt:.1f}s region {share:.2f}')
        if push is None: bl.save_png(f'{out}/{nm}.png', post.finish(comps[k])); comps.pop(k)
    for f_ in ('_plate.png', '_s.png'):
        try: os.remove(f'{out}/{f_}')
        except OSError: pass
    for i in pics:
        k = keys[i]
        if push is None:
            if k == plate and not os.path.exists(f'{out}/{names[k]}.png'): bl.save_png(f'{out}/{names[k]}.png', post.finish(plate_rgb))
            lg['pictures'].append(dict(i=i, t=round(START[name] + i / 15, 3), file=names[k] + '.png', state=repr(k)))
        else:                                                           # a 2D push: every picture its own crop of its state's picture
            z, cx, cy = push(i); src = comps.get(k)
            if src is None: continue
            cw, ch = rw / z, rh / z; x0 = min(max(cx - cw / 2, 0), rw - cw); y0 = min(max(cy - ch / 2, 0), rh - ch)
            from PIL import Image
            im = post.finish(src); im = Image.fromarray(im).crop((int(round(x0)), int(round(y0)), int(round(x0 + cw)), int(round(y0 + ch)))).resize((W, H_), Image.LANCZOS)
            im.save(f'{out}/p{i:03d}.png'); lg['pictures'].append(dict(i=i, t=round(START[name] + i / 15, 3), file=f'p{i:03d}.png', state=repr(k)))
    lg['camera'] = LOG.get('cam_' + name)
    json.dump(lg, open(f'{out}/shot.json', 'w'), indent=1, default=str); bl.log('DONE', name, len(order), 'states')


def hide_from_camera(keep):
    hidden = []
    for o in bpy.data.objects:
        if o.type in ('MESH', 'CURVES', 'CURVE', 'SURFACE', 'FONT') and o not in keep and o.visible_camera: o.visible_camera = False; hidden.append(o)
    return hidden


for o in bpy.data.objects:
    if o.name == 'fb' or o.name.startswith('fb.'): o.visible_camera = False; o.visible_glossy = False
    if o.type == 'MESH' and any(ms.material is not None and 'velvet' in ms.material.name for ms in o.material_slots): o.visible_glossy = False


# ================================================================================================ the shots
def shot_two(name, him):
    """s29, s31, s33: P4's two-shot at her door, lower and closer (less floor)."""
    loc = (-2.4, -3.7, 1.25); tgt = aim(loc, (.50, -.12, 1.30), (237 / 540, 560 / 960), 35.0)
    him.root.location = (1.45, -.80, 0.0); him.root.rotation_euler = (0, 0, R(288.52))
    LOG['cam_' + name] = set_camera(loc, tgt, 35.0, 5.6, (.62, -.10, 1.75))
    n = NPIC[name]
    if name == 's29':
        DOORA = [18.0, 62.0, 88.0, 96.0]; WALK = [(.30, 1.25), (.28, 1.17), (.20, .99), (.10, .78), (.03, .60), (0.0, .52)]

        def st(i):
            w = WALK[min(i, 5)]; return (DOORA[min(i, 3)], w, .012 if i in (1, 3) else 0.0, 'oh' if i < 16 else 'hold', MOUTH['s29'][i])
        keys = {i: st(i) for i in range(n)}; plate = st(6); him.neck.rotation_euler = [R(a) for a in (-4, -6, -40)]

        def apply(k):
            door, w, bob, face, s = k; set_door(door); t = 0.0
            E = GH.expr('oh') if face == 'oh' else MV.face_blend('oh', 'giggle', .6)
            t += her_build(E, 'stand', GH.POSE['oh'] if face == 'oh' else (2, 5, 1), REST_ARMS, (w[0], w[1], HER_AT[2] + bob))
            hk = ('voice', s, 'm'); t += him.head(hk); t += him.arm((-1, 'pistol', 12.0)) + him.arm((1, 'hang', 0))
            him.show(True, arms=[(-1, 'pistol', 12.0), (1, 'hang', 0)], head=hk); return t

        def moving(k):
            q = plate; objs, ex, sh = [], [], False
            if k[0] != q[0] or k[1] != q[1] or k[2] != q[2]: objs += her_objs() + [o for o, _ in LEAF]; ex += HOLE; sh = True
            elif k[3] != q[3]: objs += her_head_objs()
            if k[4] != q[4]: objs += him.head_objs()
            return objs, ex, sh
    elif name == 's31':
        def st(i):
            return (MOUTH['s31'][i] if i < 17 else 0, 12.0 if i < 17 else (18.0 if i == 17 else 26.0))
        keys = {i: st(i) for i in range(n)}; plate = (0, 26.0); him.neck.rotation_euler = [R(a) for a in (-2, -4, -38)]

        def apply(k):
            s, drop = k; set_door(96.0); t = her_build(GH.expr('tease', open=HER_OPEN[s]), 'stand', GH.POSE['tease'], REST_ARMS, HER_AT)
            hk = ('halflaugh', 0, 'm'); t += him.head(hk); t += him.arm((-1, 'pistol', drop)) + him.arm((1, 'hang', 0))
            him.show(True, arms=[(-1, 'pistol', drop), (1, 'hang', 0)], head=hk); return t

        def moving(k):
            objs = []
            if k[0] != plate[0]: objs += her_head_objs()
            if k[1] != plate[1]: objs += him.arm_objs()
            return objs, [], k[1] != plate[1]
    else:                                                               # s33: "You could've just asked." The mask is up now; the banana down
        keys = {i: MOUTH['s33'][i] for i in range(n)}; plate = 0; him.neck.rotation_euler = [R(a) for a in (2, -4, -36)]

        def apply(s):
            set_door(96.0); t = her_build(GH.expr('moved'), 'stand', GH.POSE['moved'], REST_ARMS, HER_AT)
            hk = ('scold', s, 'up'); t += him.head(hk); t += him.arm((-1, 'pistol', 64.0)) + him.arm((1, 'hang', 0))
            him.show(True, arms=[(-1, 'pistol', 64.0), (1, 'hang', 0)], head=hk, mask=1.0); return t

        def moving(s):
            return him.head_objs(), [], False
    door_lights([np.array(him.info['head'].matrix_world.translation), np.array([0, .52, 1.70])])
    groups = lambda: dict(him=him.objs(), her=her_objs())
    run_shot(name, keys, plate, apply, moving, groups)


def shot_do(him):
    """s32: his close at her door (his face sheet's lens and height), pushing the mask up by "I know."."""
    name = 's32'; n = NPIC[name]; her_hide(True)
    him.root.location = (1.45, -.80, 0.0); him.root.rotation_euler = (0, 0, R(-110.0)); hr_ = (6, 4, -12); him.neck.rotation_euler = [R(a) for a in hr_]
    bpy.context.view_layer.update()
    Rn = np.asarray(S.euler(*hr_), float)
    at_head = lambda p: O.NECK + Rn @ (O.HEAD - O.NECK + O.HS * np.asarray(p, float))     # a point of his head, in his body's frame
    mask_lo, mask_hi = at_head((.30, -.88, .12)), at_head((.26, -.62, .78))
    HANDS = {1: (mask_lo + np.array([.02, -.10, -.36]), (0, .25, 1)), 2: ((mask_lo + mask_hi) / 2 + np.array([.03, -.12, -.36]), (0, .35, 1)),
             3: (mask_hi + np.array([.04, -.10, -.36]), (0, .45, 1)), 4: (mask_lo + np.array([.10, -.18, -.70]), (.1, .1, 1))}
    seq = {0: (1, 0.0, 'm'), 1: (2, .5, 'up'), 2: (3, 1.0, 'up'), 3: (4, 1.0, 'up')}

    def st(i):
        h, mk, kind = seq.get(i, (0, 1.0, 'up')); return (h, mk, kind, MOUTH['s32'][i])
    keys = {i: st(i) for i in range(n)}; plate = st(n - 1)

    def apply(k):
        h, mk, kind, s = k; hk = ('iknow', s, kind); t = him.head(hk)
        arms = [(-1, 'pistol', 64.0)] + ([(1, 'hang', 0)] if h == 0 else [(1, 'mask', h)]); t += him.arm((-1, 'pistol', 64.0))
        if h == 0: t += him.arm((1, 'hang', 0))
        elif (1, 'mask', h) not in him.arms:
            wr, Yv = HANDS[h]; tt = time.time(); before = set(bpy.data.objects.keys()); him.arm((1, 'mask', (tuple(wr), tuple(Yv))))
            him.arms[(1, 'mask', h)] = him.arms.pop((1, 'mask', (tuple(wr), tuple(Yv)))); t += time.time() - tt
        him.show(True, arms=arms, head=hk, mask=mk); return t

    def moving(k):
        objs = him.head_objs() + him.arm_objs(); return objs, [], True
    apply(plate); bpy.context.view_layer.update()
    hc = np.array(him.info['head'].matrix_world.translation)
    for k_, (hr, _, _) in him.heads.items():
        if not hr.hide_render: hc = np.array(hr.matrix_world.translation)
    her_face = np.array(HER_AT) + [0, 0, 1.50]; dvec = her_face - hc; dvec[2] = 0; dvec /= np.linalg.norm(dvec)
    eye = hc + np.array([0, 0, .06 * O.SC]); loc = eye + dvec * 11 * O.SC
    LOG['cam_' + name] = set_camera(loc, aim(loc, hc, SAFE_C, 138.0), 138.0, 1.6, hc - dvec * .45 * O.SC)
    hidden = hide_from_camera(set(him.objs()) | set(o for objs in him.arms.values() for o in objs) | set(him.head_objs()))
    cv = T.velvet_curtain('do_back', -2.2, 2.2, 0.0, -.5, 4.6, 6.5, .17, tm['velvet'], 4, nx=360, hem=.05)
    back = hc - dvec * 3.2; back[2] = 0; cv.matrix_world = Matrix.Translation(back.tolist()) @ Matrix.Rotation(math.atan2(-dvec[0], dvec[1]) + math.pi, 4, 'Z')
    door_lights([hc], hall=False)
    bl.light('AREA', tuple(hc + dvec * 1.6 + [0, 0, .5]), tuple(hc), 160, bl.kelvin(2700), 1.0, name='hall_spill')
    bl.light('SPOT', tuple(back + [0, 0, 5.0] + dvec * 1.2), tuple(back + [0, 0, 2.0]), 260, (1, .50, .42), .5, spot=58, blend=1.0, name='glow_back')
    run_shot(name, keys, plate, apply, moving, lambda: dict(him=him.objs()))
    for o in hidden: o.visible_camera = True
    cv.hide_render = True; her_hide(False)


LPOSE = dict(                                                           # her laugh, bigger (HQ): the head further back, more bounce
    L0=dict(e=.70, head=(-14, -3, 4), lean=-2.5, up=.014, open=.90, hand=.03),
    L1=dict(e=.88, head=(-24, -5, 5), lean=-5.0, up=.008, open=.70),
    L2=dict(e=1.0, head=(-35, -4, 4), lean=-9.0, up=.040, open=.85, neck=-.018, hand=.07),
    A1=dict(e=1.0, head=(-33, -10, 7), lean=-8.0, up=.042, open=1.0, neck=-.018, hand=.06),
    A2=dict(e=1.0, head=(-32, 4, 1), lean=-7.5, up=.038, open=.96, neck=-.016, hand=.055),
    B1=dict(e=1.0, head=(-20, -5, 5), lean=-3.5, up=.000, open=.55, hand=-.015),
    C=dict(e=1.0, head=(-15, -2, 4), lean=-2.0, up=-.012, open=.42, hand=-.035),
    S1=dict(e=.82, head=(-10, 1, 4), lean=-1.5, up=-.008, open=.32),
)


def seq30():
    out, a = [], 0
    for j, db in enumerate(LOUD30[:NPIC['s30']]):
        i = j
        if i == 0: k = 'L0'
        elif i == 1: k = 'L1'
        elif i in (2, 3, 4): k = 'L2'
        elif i >= 18: k = 'S1'
        elif db >= -22: k = ('A1', 'A2')[a % 2]; a += 1
        elif db >= -36: k = 'B1'
        else: k = 'C'
        out.append(k)
    return out


def dg_camera(name):
    loc = (1.15, -1.85, 1.66); LOG['cam_' + name] = set_camera(loc, aim(loc, (.0, .48, 1.55), SAFE_C, 44.0), 44.0, 2.8, (.0, .44, 1.70))


def shot_laugh():
    name = 's30'; seq = seq30(); keys = {i: seq[i] for i in range(NPIC[name])}; set_door(96.0)

    def apply(k):
        p = LPOSE[k]; e = p['e']
        lift_ = lambda a: (tuple(np.array(a[0]) + [0, 0, p.get('hand', 0) * .5]), tuple(np.array(a[1]) + [0, 0, p.get('hand', 0)])) + tuple(a[2:])
        arms = {'r': lift_(arm_lerp(REST_R, LAUGH_R, e)), 'l': lift_(arm_lerp(REST_L, LAUGH_L, e)), 'lean': p['lean'], 'bag': None}
        return her_build(GH.expr('laugh', open=p['open'], teeth=1 if p['open'] > .5 else 0), 'laugh', p['head'], arms, HER_AT, up=p['up'], neck=p.get('neck', 0.0))
    apply('C'); dg_camera(name); door_lights([np.array(HERB['info']['head'].matrix_world.translation)])
    run_shot(name, keys, 'C', apply, lambda k: (her_objs(), [], True), lambda: dict(her=her_objs()))


def shot_sniff():
    name = 's34'; n = NPIC[name]; set_door(96.0)
    keys = {i: (0 if i == 0 else 1, MOUTH['s34'][i]) for i in range(n)}; plate = (1, 0)

    def apply(k):
        up_, s = k; hr = (-12, 4, -8) if up_ == 0 else GH.POSE['sniff']
        E = GH.expr('sniff', open=HER_OPEN[s], press=.65 if s == 0 else 0.0)
        return her_build(E, 'stand', hr, REST_ARMS, HER_AT)
    apply(plate); dg_camera(name); door_lights([np.array(HERB['info']['head'].matrix_world.translation)])
    run_shot(name, keys, plate, apply, lambda k: (her_head_objs(), [], True), lambda: dict(her=her_objs()))


def shot_knock():
    """s13b: a punishment, not company: his stern on-duty face at her teal door, a gloved knock (two knocks, about 21.3 and 21.6)."""
    name = 's13b'; n = NPIC[name]; set_door(0.0)
    him = Him('duty', True, OH.expr('scold', smile=-.10, tilt_r=.40, tilt_l=.40, brow_r=.12, brow_l=.14, press=.9), ('stern', 0, 'c'), (.25, -.30, 0.0), 155.0, (2, 0, -50))
    hk = ('stern', 0, 'c')
    seq = {6: 'back', 7: 'hit', 10: 'back', 11: 'hit'}                  # knocks land at 21.30 and 21.63
    keys = {i: seq.get(i, 'ready') for i in range(n)}; plate = 'ready'

    def apply(k):
        t = him.arm((-1, 'knock', k)) + him.arm((1, 'hang', 0)); him.show(True, arms=[(-1, 'knock', k), (1, 'hang', 0)], head=hk); return t
    apply(plate)
    hc = np.array(him.info['head'].matrix_world.translation); loc = (1.55, -2.4, 2.0)   # (clear of the reel column at x 1.9, y -1.35)
    LOG['cam_' + name] = set_camera(loc, aim(loc, (.30, -.05, 1.85), SAFE_C, 40.0), 40.0, 4.0, tuple(hc))
    clear_lights(); bl.world((.025, .028, .040), .35)
    bl.light('SPOT', (-1.6, -9.8, 6.2), (.2, 0, 1.6), 3800, bl.kelvin(5200), .16, spot=24, blend=.35, name='follow')
    bl.light('SPOT', tuple(hc + [1.6, -2.4, 1.6]), tuple(hc), 900, bl.kelvin(5600), .12, spot=12, blend=.5, name='stern_key')
    bl.light('AREA', (-2.6, -3.5, 2.4), (0, .3, 1.5), 120, bl.kelvin(6500), 1.6, name='cold_fill')
    bl.light('AREA', (-1.2, -1.0, 3.6), tuple(hc), 120, bl.kelvin(7000), .8, name='rim')
    run_shot(name, keys, plate, apply, lambda k: (him.arm_objs(), [], True), lambda: dict(him=him.objs(), fist=him.arm_objs((-1, 'knock', 'hit'))))
    him.show(False)


def shot_dusk():
    """s26: dusk on the steps, his boots on the bottom step; he checks his watch, then looks to his dent where her full mug is."""
    name = 's26'; n = NPIC[name]
    mg = P.mug(pm, 'mug_his', tea=True, seed=1, **P.HIS); z_, sx_, sy_, _g = P.seat_on(F.steps_sdf()[0], -.44, .30, P.HIS['r'] * .955 - .004, sink=.010)
    P.place_mug(mg, -.44, .30 + YS, z_, sx_, sy_, 140); SHOT26['mug'] = mg
    him = Him('duty', True, OH.expr('watch'), ('watch', 0, 'c'), (-1.02, -.86, .25), 5.0, (0, 0, 0))
    hk = ('watch', 0, 'c')
    E_ = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: .33, 5: .66}
    keys = {i: ('look' if i >= 24 else E_.get(i, 1.0)) for i in range(n)}; plate = 1.0
    HR = lambda v: (0, 0, 0) if v == 0.0 else tuple(np.array(OH.POSE['watch']) * v) if v != 'look' else (-6, 0, 32)

    def apply(k):
        v = 1.0 if k == 'look' else k; t = him.arm((1, 'watch', v)) + him.arm((-1, 'hang', 0))
        him.neck.rotation_euler = [R(a) for a in HR(k if k == 'look' else v)]
        him.show(True, arms=[(1, 'watch', v), (-1, 'hang', 0)], head=hk); return t

    def moving(k):
        return him.arm_objs() + him.head_objs(), [], True
    apply(plate); hc = np.array(him.info['head'].matrix_world.translation)
    loc = (.55, -5.15, .95); LOG['cam_' + name] = set_camera(loc, aim(loc, (-1.02, -.86, 1.62), SAFE_C, 40.0), 40.0, 5.6, (-1.02, -.86, 1.6))
    dusk_lights(hc)
    run_shot(name, keys, plate, apply, moving, lambda: dict(him=him.objs()))
    him.show(False)


SHOT26 = {}


def shot_sitmug():
    """s27: he sits in his dent with her full, cold mug; a slow push (2D, from a larger picture)."""
    name = 's27'; n = NPIC[name]
    if SHOT26.get('mug') is not None:
        for o in [SHOT26['mug']] + list(SHOT26['mug'].children_recursive): o.hide_render = True
    t0 = time.time(); root, info = O.sit(OH.expr('mug'), pose='sit_hold', outfit='duty', cap=True, steam_k=0.0, detail=A['detail'], fur=A['fur'], pm=pm)
    root.parent = st; neck = info['head'].parent; bpy.context.view_layer.update(); bs = time.time() - t0
    keys = {i: 0 if i < 20 else 1 for i in range(n)}; plate = 0
    sit_hr = O.SITS['sit_hold']['head']

    def apply(k):
        neck.rotation_euler = [R(a) for a in (sit_hr if k == 0 else (sit_hr[0] + 7, sit_hr[1], sit_hr[2] - 2))]; bpy.context.view_layer.update(); return 0.0
    hd_objs = [o for o in [info['head']] + list(info['head'].children_recursive) if o.type in ('MESH', 'CURVES')]
    apply(0); hc = np.array(info['head'].matrix_world.translation); mugc = np.array(info['mug'].matrix_world.translation)
    rw, rh = int(round(W * 1.12 / 2) * 2), int(round(H_ * 1.12 / 2) * 2)
    loc = (.95, -3.55, 1.12); seat = np.array(O.DENT) + [0, YS, 0]
    LOG['cam_' + name] = set_camera(loc, aim(loc, tuple(seat + [0, -.36, .62]), SAFE_C, 44.0, rw, rh), 44.0, 4.0, tuple(hc))
    dusk_lights(hc)
    c_ = project([(hc + mugc) / 2], rw, rh)[0]

    def push(i):
        e = i / max(1, n - 1); e = e * e * (3 - 2 * e); z = 1.0 + .12 * e
        return z, rw / 2 + (c_[0] - rw / 2) * e, rh / 2 + (c_[1] - rh / 2) * e
    run_shot(name, keys, plate, apply, lambda k: (hd_objs, [], False), lambda: dict(him=[o for o in root.children_recursive if o.type in ('MESH', 'CURVES')]), push=push, rw=rw, rh=rh)
    LOG['s27_build_s'] = round(bs, 1)


def shot_last():
    """s35, the last picture: the two of them from behind on her doorstep, two steaming mugs between them; only the steam moves."""
    name = 's35'; n = NPIC[name]; set_door(96.0)
    seat = np.array([.40, .10, .19]); loc = seat + np.array([0, -.035, -.50])
    her_build(GH.expr('moved'), 'sit', (-4, 0, -14), dict(feet_z=-loc[2]), tuple(loc), yaw=0.0)
    sp = bl.empty('door_dents', tuple(np.array([-.40, .10, .19]) - np.array(O.DENT)))
    hr, hi = O.sit(OH.expr('halflaugh'), pose='sit_hold', outfit='off', cap=False, mask='bandit', mug=False, headrot=(2, 0, 6), pm=pm, detail=A['detail'], fur=A['fur']); hr.parent = sp
    hers = P.mug(pm, 'k_mug_hers', tea=True, seed=2, **P.HERS); hers.location = (.13, .16, .19); hers.rotation_euler = (0, 0, R(-60))
    his = P.mug(pm, 'k_mug_his', tea=True, seed=1, **P.HIS); his.location = (-.12, .18, .19); his.rotation_euler = (0, 0, R(200))   # both on the step between them
    bpy.context.view_layer.update()
    smat = P.steam_anim_mat('p_steam_t'); STEAM = []
    mugs = [(his, P.HIS['h'], P.HIS['r'], 1, (-.02, .05)), (hers, P.HERS['h'], P.HERS['r'], 2, (.02, .05))]
    li = lambda V: np.full((len(V), 3), 1.15)

    def apply(k):
        for o in STEAM: bpy.data.objects.remove(o, do_unlink=True)
        STEAM.clear()
        if k is None: return 0.0
        t = 6.0 + (k % 10) / 15                                         # ten steam pictures, looped (a 0.67 s cycle)
        for mug, h, r, sd, lean in mugs:
            zt = h - .036; ri = P.mug_profile(r, h)[2]
            STEAM.extend(P.steam_t(mug, (0.0, 0.0, zt), t, smat, light=li, name=f'steam{sd}_', r=ri(zt) * .7, seed=sd + 7, lean=lean, dens=1.0, n=4, width=1.5, height=.80, alpha=.55))
        bpy.context.view_layer.update(); return 0.0
    keys = {i: i % 10 for i in range(n)}; plate = None
    loc_c = (0.02, 1.30, 1.90); LOG['cam_' + name] = set_camera(loc_c, aim(loc_c, (0.0, .10, .85), SAFE_C, 30.0), 30.0, 4.0, (0.0, .16, .60))   # from behind and above: the mugs between them
    clear_lights(); bl.world((.025, .025, .040), .30)
    bl.light('AREA', (.1, 2.2, 2.6), (0, .1, 1.0), 260, bl.kelvin(2600), 1.4, name='hall_lamp')
    bl.light('SPOT', (-1.6, -9.8, 6.2), (0, .1, .9), 3600, bl.kelvin(4300), .16, spot=20, blend=.35, name='follow')
    bl.light('AREA', (2.5, -3.0, 2.0), (0, .1, .9), 90, bl.kelvin(5200), 1.5, name='side_fill')
    bl.light('AREA', (-.6, .9, 2.2), (0, .1, .7), 60, bl.kelvin(3000), .6, name='mug_fill')
    run_shot(name, keys, None, apply, lambda k: (list(STEAM), [], False),
             lambda: dict(her=her_objs(), him=[o for o in hr.children_recursive if o.type in ('MESH', 'CURVES')]))


# ------------------------------------------------------------------------------------------------ run what this job asks for
T0 = time.time()
need_off = any(s in SHOTS for s in ('s29', 's31', 's32', 's33'))
if need_off:
    tb = time.time(); set_door(96.0); her_build(GH.expr('oh'), 'stand', GH.POSE['oh'], REST_ARMS, HER_AT)
    HIM_OFF = Him('off', False, OH.expr('voice', **HIS_SHAPE[0]), ('voice', 0, 'm'), (1.45, -.80, 0.0), 288.52, (-4, -6, -40), whistle=True)
    LOG['build_off_s'] = round(time.time() - tb, 1)
for s in SHOTS:
    ts = time.time()
    if s in ('s29', 's31', 's33'): shot_two(s, HIM_OFF)
    elif s == 's32': shot_do(HIM_OFF)
    elif s == 's30': shot_laugh()
    elif s == 's34': shot_sniff()
    elif s == 's13b': shot_knock()
    elif s == 's26': shot_dusk()
    elif s == 's27': shot_sitmug()
    elif s == 's35': shot_last()
    LOG['wall_' + s] = round(time.time() - ts, 1)
json.dump(LOG, open(f'{OUTROOT}/job_{A["set"]}_{"_".join(SHOTS)}.json', 'w'), indent=1, default=str)
bl.log('ALL DONE', round(time.time() - T0, 1))
