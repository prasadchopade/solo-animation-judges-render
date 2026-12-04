# P2, the flicker and price test, shot A: frame 0's giggle. Frame 0's scene exactly (s/gran_frame0.py: the teller with sleeves, the
# raspberry mask, the calm floor), eight poses on twos (k = 0..7 at t = k/15 s): from the robber's grin her bag hand rises from her
# chest to her lips, her head dips and sinks a touch into her shoulders, her eyes go to crescents; the bag slides to the crook of her
# elbow and swings a little; the banana arm and everything else stays put. Pose(t) is a pure function of t (fixed seeds throughout).
# One Blender run: the set and lights built once, her built for every pose. Renders, at frame 0's samples and settings:
#   the plate (k=0 whole), the eight pictures inside one border region (only what moves), k=3 and k=7 whole, and a mask of her per pose.
# The regions are laid over the plate in linear light and finished like frame 0.
import sys, os, json, time; sys.path.insert(0, os.getcwd())
import numpy as np, bpy, math
from mathutils import Matrix, Vector, Euler
from jl import bl, sdf as S, mats as M, post, hand as H
from d1 import gran, gran_head as GH, gran_body as GB, props as P, flats as F, theatre as T
A = bl.args(w=1080, h=1920, spp=72, name='giggle', detail=1.0, fur=1.0, lens=40.0, bag=.95, ban=1.15, bx=.60, by=1.018, bz=-.30, hx=-.40, hy=-1.05, yaw=82.0,
            cx=.02, cy=-4.8, cz=2.05, tx=.06, tz=1.40, face=1.0, glove=.72, bell=.40, reach=.44, rise=.18, strap=1.0, rest=.093, hook_at=.60,
            mug_lean=10.0, brows='arch', fins=1, foot=14.0, fstop=6.3, seat=0,
            ks='0,1,2,3,4,5,6,7', whole='0,3,7', margin=24, ext_r=60, ext_d=60, feather=16, mask_spp=4, box='', ref=1)     # box: x0,y0,x1,y1 to fix the region
GH.OPTS.update(brows=A['brows'], fins=bool(A['fins']), seat=bool(A['seat']))
OUT = 'out/' + A['name']; os.makedirs(OUT, exist_ok=True)
W_, H_ = int(A['w']), int(A['h'])
TIMES = dict(per_k={}); t_start = time.time()
bl.reset(); R = math.radians
CAM = np.array([A['cx'], A['cy'], A['cz']]); TGT = np.array([A['tx'], 0.0, A['tz']])
# ---------------------------------------------------------------- the set: frame 0's, built once
t0 = time.time()
m = T.build(T.materials(), tuple(CAM), foot_power=A['foot'], boards='calm', apron='plain')
pm = P.materials(m)
BL = np.array([A['bx'], A['by'], A['bz']]); bank, binfo = F.bank(pm, m, y=.30, bell_x=A['bell'], lamp=10.0); bank.location = tuple(BL)
SILL, BELL = np.array(binfo['sill']) + BL, np.array(binfo['bell_top']) + BL
P.teller(pm, 'up', tuple(SILL), tuple(BELL), fuzz=3000)
gm = bpy.data.materials.get('p_glove')
if gm is not None and A['glove'] < 1:
    nt = gm.node_tree; pb = next((n for n in nt.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled'), None)
    if pb is not None and pb.inputs['Base Color'].links:
        src = pb.inputs['Base Color'].links[0].from_socket
        mx_ = nt.nodes.new('ShaderNodeMix'); mx_.data_type = 'RGBA'; mx_.blend_type = 'MULTIPLY'; mx_.inputs[0].default_value = 1.0
        nt.links.new(src, mx_.inputs[6]); mx_.inputs[7].default_value = (A['glove'],) * 3 + (1,); nt.links.new(mx_.outputs[2], pb.inputs['Base Color'])
TIMES['set_build_s'] = round(time.time() - t0, 1)


def arm(reach, rise, yaw, out=.10, l1=.27, l2=.30):
    """Her banana arm, as frame 0: the fist reach along the screen's x and rise above her shoulder; the elbow down and out."""
    sh = np.array([.29, .045, 1.005]); y_ = R(yaw); side = np.array([math.cos(y_), -math.sin(y_), 0.0])
    wr = sh + side * reach + np.array([0, 0, rise]); d = wr - sh; L = np.linalg.norm(d); L = min(L, l1 + l2 - .011)
    a = (l1 ** 2 - l2 ** 2 + L ** 2) / (2 * L); h = math.sqrt(max(l1 ** 2 - a ** 2, 0)); dn = d / np.linalg.norm(d)
    pole = np.array([out, .10, -1.0]); pole = pole - (pole @ dn) * dn; pole /= np.linalg.norm(pole)
    return tuple(sh + dn * a + pole * h), tuple(sh + dn * L), tuple(side)


# ---------------------------------------------------------------- the move: pose(t), a pure function of t
T7 = 7 / 15.0                                                          # the giggle is reached at k = 7


def ease(t):
    u = min(max(t / T7, 0.0), 1.0); return u * u * (3 - 2 * u)


def Reul(d):
    x, y, z = np.radians(d)
    Rx = np.array([[1, 0, 0], [0, math.cos(x), -math.sin(x)], [0, math.sin(x), math.cos(x)]]); Ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    Rz = np.array([[math.cos(z), -math.sin(z), 0], [math.sin(z), math.cos(z), 0], [0, 0, 1]]); return Rz @ Ry @ Rx


ROB, GIG = GH.expr('robber'), GH.expr('giggle')
HR0 = np.array(GH.POSE['robber'], float) + [0, 0, -24.0 - (A['yaw'] - 55.0)]  # frame 0's head
HR7 = HR0 + np.array([12.0, 4.0, 4.0])                                  # dipped a touch, a little tilt
SINK = -.015                                                           # her head sinks a touch between her shoulders: the giggle's shrug
NECK, HEAD_AT, HSC = np.array(GB.NECK, float), np.array(GB.HEAD_AT, float), GB.HSC
MOUTH_H = np.array([0, -.83, -.40])                                    # her lips, in head units


def mouth(hr, sink=0.0):
    return NECK + np.array([0, 0, sink]) + Reul(hr) @ (HEAD_AT + HSC * MOUTH_H)


HR_G = np.array(GH.POSE['giggle'], float); WR_G = np.array([-.10, -.54, .89]); FY_G = np.array([.35, -.40, .80]); FC_G = np.array([.05, 1, .10])   # the body sheet's giggle hand
RREL = Reul(HR7) @ Reul(HR_G).T
SH = np.array([-.290, .045, 1.005]); EL0 = np.array([-.430, .08, .775]); WR0 = np.array([-.470, -.16, .920]); FY0 = np.array([-.05, -1, .25]); FC0 = np.array([.6, 0, -.8])
L1, L2 = np.linalg.norm(EL0 - SH), np.linalg.norm(WR0 - EL0)
WR7 = mouth(HR7, SINK) + RREL @ (WR_G - mouth(HR_G)); FY7 = RREL @ FY_G; FC7 = RREL @ FC_G
_d0 = (WR0 - SH) / np.linalg.norm(WR0 - SH); POLE0 = (EL0 - SH) - ((EL0 - SH) @ _d0) * _d0; POLE0 /= np.linalg.norm(POLE0)
POLE7 = np.array([-.4, .2, -1.0]); POLE7 /= np.linalg.norm(POLE7)


def unit(v):
    v = np.asarray(v, float); return v / np.linalg.norm(v)


def bag_arm(e):
    """Her bag hand from her chest to her lips: the wrist on a slight arc forward, the elbow solved from her shoulder."""
    wr = WR0 + (WR7 - WR0) * e + np.array([0, -.05, .02]) * math.sin(math.pi * e)
    pole = unit(POLE0 * (1 - e) + POLE7 * e)
    d = wr - SH; L = min(np.linalg.norm(d), L1 + L2 - 1e-4); dn = d / np.linalg.norm(d)
    a = (L1 ** 2 - L2 ** 2 + L ** 2) / (2 * L); h = math.sqrt(max(L1 ** 2 - a ** 2, 0)); p = pole - (pole @ dn) * dn; p /= np.linalg.norm(p)
    return SH + dn * a + p * h, SH + dn * L


def hblend(a, b, e):
    out = {}
    for f_ in a:
        va, vb = a[f_], b[f_]
        if isinstance(va, str) or isinstance(vb, str): out[f_] = vb if e > .5 else va; continue
        t_ = []
        for x, y in zip(va, vb):
            if isinstance(x, (tuple, list)): t_.append(tuple(unit(np.array(x) + (np.array(y) - np.array(x)) * e)))
            else: t_.append(x + (y - x) * e)
        out[f_] = tuple(t_)
    return out


def face(e):
    E = {}
    for k_, v in ROB.items():
        g = GIG.get(k_, v)
        if isinstance(v, (tuple, list)): E[k_] = tuple(a + (b - a) * e for a, b in zip(v, g))
        elif isinstance(v, (int, float)) and not isinstance(v, bool): E[k_] = v + (g - v) * e
        else: E[k_] = v
    E['squeeze'] = 1 if e >= .85 else 0                                 # the lids give way to crescents when they're nearly shut
    E['teeth'] = 1 if e < .5 else 0; E['teethw'] = ROB.get('teethw', 1.0)
    return E


def pose(k):
    t = k / 15.0; e = ease(t); el, wr = bag_arm(e)
    return dict(t=t, e=e, E=face(e), hr=tuple(HR0 + (HR7 - HR0) * e), neck_off=(0.0, 0.0, SINK * e), hook_at=A['hook_at'] * (1 - e),
                bag_swing=7.0 * math.sin(math.pi * e),
                arms={'r': (tuple(el), tuple(wr), H.POSES['rest'] if e == 0 else hblend(H.POSES['rest'], H.POSES['heart'], e), tuple(unit(FY0 + (FY7 - FY0) * e)),
                            tuple(unit(FC0 + (FC7 - FC0) * e)))})


# ---------------------------------------------------------------- her, every pose, built up front (hidden until her turn)
hm = GB.materials()
el_, wr_, aim_ = arm(A['reach'], A['rise'], A['yaw'])
HER = np.array([A['hx'], A['hy'], 0])
KS = [int(x) for x in str(A['ks']).split(',')]; WHOLE = [int(x) for x in str(A['whole']).split(',') if x != '']
builds = {}


def build_her(k):
    p = pose(k); before = set(o.name for o in bpy.data.objects); tb = time.time()
    root, info = GB.build(p['E'], 'rob', mask='bandit', detail=A['detail'], fur=A['fur'], headrot=p['hr'], m=hm, bag_sc=A['bag'], bag_yaw=-A['yaw'],
                          ban_sc=A['ban'], strap=A['strap'], rest=A['rest'], hook_at=p['hook_at'], mug_lean=A['mug_lean'],
                          gun=dict(el=el_, wr=wr_, aim=aim_, back=(0, 0, 1.0)), arms=p['arms'], neck_off=p['neck_off'], bag_swing=p['bag_swing'])
    root.location = tuple(HER); root.rotation_euler = (0, 0, R(A['yaw']))
    for o in bpy.data.objects:                                          # she's three-quarters to us: thin glass, so both eyes read
        if o.name not in before:
            if o.name.startswith('g_lensM'): o.hide_render = True
            if o.name.startswith('g_lensT'): o.hide_render = False
    bpy.context.view_layer.update()
    objs = [o for o in bpy.data.objects if o.name not in before]
    TIMES['per_k'].setdefault(k, {})['build_s'] = round(time.time() - tb, 1)
    bl.log(f'BUILT k={k} e={p["e"]:.3f} in {time.time() - tb:.1f}s, {len(objs)} objects')
    return dict(root=root, info=info, objs=objs, hidden={o.name: o.hide_render for o in objs}, pose=p)


def centre(objs, fallback):
    pts = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
    return np.array(sum(pts, Vector()) / len(pts)) if pts else fallback


def show(k):
    for k2, b in builds.items():
        for o in b['objs']: o.hide_render = b['hidden'][o.name] if k2 == k else True


OFFM = Matrix.Translation((0.0, -.03, -.62))                         # (her upper body is built round (0, .03, .62))


def head_mat(up, p):
    return (up.matrix_world @ OFFM @ Matrix.Translation([float(a) + float(c) for a, c in zip(GB.NECK, p['neck_off'])]) @ Euler([math.radians(a) for a in p['hr']], 'XYZ').to_matrix().to_4x4()
            @ Matrix.Translation([float(a) for a in GB.HEAD_AT]) @ Matrix.Scale(GB.HSC, 4))


def bag_mat(up, p):
    el, wr = np.array(p['arms']['r'][0], float), np.array(p['arms']['r'][1], float); bsc = A['bag']
    hook = el + (wr - el) * p['hook_at'] + np.array([0, 0, .015 + A['rest']]); top = (.41 + .42 * A['strap'] + .019) * bsc
    Mb = (Matrix.Translation([float(a) for a in hook]) @ Matrix.Rotation(R(p['bag_swing']), 4, 'X') @ Matrix.Rotation(R(18), 4, 'Y') @ Matrix.Rotation(R(14 - A['yaw']), 4, 'Z')
          @ Matrix.Translation((0, 0, -top)) @ Matrix.Scale(bsc, 4))
    return up.matrix_world @ OFFM @ Mb


if A['ref'] or 0 in KS:
    builds[0] = build_her(0)                                           # the lights' reference is k=0 (rendered only if asked for)
    REFB = builds[0]
else:                                                                  # pose 0's anchors worked out from another pose's build (checked against that build's own)
    k1 = KS[0]; builds[k1] = build_her(k1); REFB = builds[k1]
ANCH = None
if REFB is not builds.get(0):
    try:
        inf = REFB['info']; up_ = inf['up']; pk, p0_ = REFB['pose'], pose(0)
        eh = (head_mat(up_, pk).translation - inf['head'].matrix_world.translation).length; eb = (bag_mat(up_, pk).translation - inf['bag'].matrix_world.translation).length
        bl.log(f'ANCHORS check against k={KS[0]}: head off by {eh:.2e}, bag by {eb:.2e}')
        if eh < 1e-4 and eb < 1e-4:
            H0, Hk = head_mat(up_, p0_), head_mat(up_, pk)
            bunk = [o for o in REFB['objs'] if o.name.startswith('g_bun')]; bk = sum((o.matrix_world @ Vector(c) for o in bunk for c in o.bound_box), Vector()) / (8 * len(bunk))
            ANCH = dict(face=np.array(H0.translation), bag=np.array(bag_mat(up_, p0_).translation) + np.array([0, 0, .30]), bun=np.array(H0 @ Hk.inverted() @ bk),
                        ban=centre([o for o in REFB['objs'] if o.name.startswith('gran_banana')], None))
    except Exception as ex:
        bl.log('ANCHORS failed:', repr(ex))
    if ANCH is None:                                                   # the formulas didn't hold: build pose 0 after all
        bl.log('ANCHORS: building pose 0 for the lights'); builds[0] = build_her(0); REFB = builds[0]
info0 = REFB['info']


if ANCH is not None:
    face0, bag, bunc, banc = ANCH['face'], ANCH['bag'], ANCH['bun'], ANCH['ban']
else:
    try:
        bag = np.array(info0['bag'].matrix_world.translation) + np.array([0, 0, .30]); face0 = np.array(info0['head'].matrix_world.translation)
    except Exception:
        bag = HER + np.array([-.40, .05, .45]); face0 = HER + np.array([0, 0, 1.59])
    objs0 = REFB['objs']
    try:
        banc = centre([o for o in objs0 if o.name.startswith('gran_banana')], face0 + np.array([.5, 0, 0])); bunc = centre([o for o in objs0 if o.name.startswith('g_bun')], face0 + np.array([-.1, .1, .3]))
    except Exception:
        banc = face0 + np.array([.5, 0, 0]); bunc = face0 + np.array([-.1, .1, .3])
bl.log('LIGHT ANCHORS face %s bag %s bun %s banana %s' % tuple(np.round(np.asarray(v, float), 5).tolist() for v in (face0, bag, bunc, banc)))
# ---------------------------------------------------------------- frame 0's lights, fixed at k=0 (a light that followed her would change the still parts)
bl.world((.030, .030, .045), .40)
bl.light('SPOT', tuple(face0 + np.array([-1.5, -3.6, 1.9])), tuple(face0), 1100 * A['face'], bl.kelvin(4100), .14, spot=10, blend=.55, name='face_key')
bl.light('SPOT', (-1.6, -9.8, 6.2), tuple(HER + [.05, 0, .95]), 4200, bl.kelvin(4300), .16, spot=17, blend=.35, name='follow')
bl.light('SPOT', (-.2, -.9, 5.6), (-.1, 2.75, 1.5), 380, (1, .50, .42), .5, spot=58, blend=1.0, name='glow_curtain')
bl.light('AREA', (-3.0, -4.6, 2.6), tuple(face0), 60, bl.kelvin(4200), 1.2, name='side_fill')
bl.light('AREA', (1.9, 2.0, 4.4), tuple(face0), 170, bl.kelvin(4600), 1.0, name='rim_cool')
rr = bl.light('AREA', (-2.4, 2.0, 2.9), tuple(face0), 130, (1, .36, .22), .9, name='rim_red'); rr.visible_glossy = False
bl.light('SPOT', tuple(banc + np.array([.25, 1.6, 1.5])), tuple(banc), 260, bl.kelvin(5200), .10, spot=9, blend=.5, name='banana_rim')
bl.light('SPOT', tuple(bunc + np.array([-.9, 1.4, 1.3])), tuple(bunc), 220, bl.kelvin(5600), .10, spot=10, blend=.5, name='bun_rim')
mf = bl.light('AREA', tuple(bag + np.array([-.55, -.75, .9])), tuple(bag), 22, bl.kelvin(4600), .9, name='bag_fill'); mf.visible_glossy = False
ls = bl.light('AREA', tuple(bag + np.array([.10, -.70, -.12])), tuple(bag), 12, bl.kelvin(5200), .9, size_y=.05, name='low_strip'); ls.visible_diffuse = False
for o in bpy.data.objects:
    if o.name == 'fb' or o.name.startswith('fb.'): o.visible_camera = False; o.visible_glossy = False
    if o.name.startswith(('swag', 'fringe', 'braid')): o.hide_render = True
    if o.type == 'MESH' and any(ms.material is not None and 'velvet' in ms.material.name for ms in o.material_slots): o.visible_glossy = False
cam = bl.camera(tuple(CAM), tuple(TGT), A['lens'], fstop=A['fstop'], focus=tuple(face0))


def gloves_b(k=.75):
    """The teller a size smaller, with arms: a white shirt cuff and a dark sleeve (frame 0's)."""
    for o in list(bpy.data.objects):
        if o.name.startswith('glove_up'): bpy.data.objects.remove(o, do_unlink=True)
    hs = .37 * k; P.teller(pm, 'up', tuple(SILL), tuple(BELL), hs=hs, fuzz=2400)
    sleeve = M.felt('t_sleeve', S.srgb('#1f2538'), scale=4, sheen=.3); cuff = M.plain('t_cuff', S.srgb('#f2eee6'), .55, sheen=.2)
    for left, fp, off, fd, bk, roll in P.TELLER['up']:
        Y = np.asarray(fd, float); Y /= np.linalg.norm(Y); pos = SILL + np.asarray(off, float); c0 = pos - Y * .93 * hs
        bl.tube_mesh('cuff_t', [c0 + Y * .01, c0 - Y * .055], .100 * k / .75, cuff, seg=24)
        path = S.catmull([c0 - Y * .05, c0 - Y * .16, c0 + np.array([0, .20, -.22]), np.array([c0[0] * .9 + SILL[0] * .1, SILL[1] + .32, SILL[2] - .26])], 8)
        bl.tube_mesh('sleeve_t', path, .093 * k / .75, sleeve, seg=24)


gloves_b()
wool = gran.wool_switch(hm); wool('rasp')
for o in REFB['objs']: o.hide_render = REFB['hidden'][o.name]
for k in KS:
    if k in builds: continue
    show(None); builds[k] = build_her(k)
    for o in builds[k]['objs']: o.hide_render = True
# ---------------------------------------------------------------- the region: everything that changes in any pose, plus shadows and a margin
f_ = (TGT - CAM) / np.linalg.norm(TGT - CAM); r_ = np.cross(f_, (0, 0, 1)); r_ /= np.linalg.norm(r_); u_ = np.cross(r_, f_); FPX = W_ * A['lens'] / 24


def project(Pw):
    d = np.asarray(Pw, float) - CAM; z = d @ f_; return np.stack([W_ / 2 + FPX * (d @ r_) / z, H_ / 2 - FPX * (d @ u_) / z], 1)


def points(o):
    mw = np.array(o.matrix_world)
    try:
        if o.type == 'MESH':
            dg = bpy.context.evaluated_depsgraph_get(); ev = o.evaluated_get(dg); me = ev.to_mesh(); n = len(me.vertices)
            co = np.empty(n * 3, np.float32); me.vertices.foreach_get('co', co); ev.to_mesh_clear(); co = co.reshape(-1, 3)
        elif o.type == 'CURVES':
            at_ = o.data.attributes['position'].data; co = np.empty(len(at_) * 3, np.float32); at_.foreach_get('vector', co); co = co.reshape(-1, 3)
        else:
            return None
    except Exception:
        co = np.array([tuple(c) for c in o.bound_box], np.float32)
    if len(co) == 0: return None
    return co.astype(float) @ mw[:3, :3].T + mw[:3, 3]


def groups(objs):
    g = {}
    for o in objs:
        base, _, suf = o.name.partition('.'); g.setdefault(base, []).append((int(suf) if suf.isdigit() else -1, o))
    return {b: [o for _, o in sorted(v, key=lambda t: t[0])] for b, v in g.items()}


tb = time.time(); BOX = {}; G0 = groups(builds[KS[0]]['objs']); moving = set()
gb = {k: groups(builds[k]['objs']) for k in KS}
bounds = {}
for k in KS:
    for base, lst in gb[k].items():
        for i, o in enumerate(lst):
            if o.hide_render and builds[k]['hidden'].get(o.name, False): continue
            pw = points(o)
            if pw is None: continue
            q = project(pw); bounds[(k, base, i)] = (q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max())
for base in set(b for k in KS for b in gb[k]):
    counts = {len(gb[k].get(base, [])) for k in KS}
    if len(counts) > 1: moving.add(base); continue
    for i in range(counts.pop()):
        b0 = bounds.get((KS[0], base, i))
        for k in KS[1:]:
            bk = bounds.get((k, base, i))
            if (b0 is None) != (bk is None) or (b0 is not None and max(abs(x - y) for x, y in zip(b0, bk)) > .5): moving.add((base, i))
box = [1e9, 1e9, -1e9, -1e9]
for (k, base, i), b in bounds.items():
    if base in moving or (base, i) in moving:
        box = [min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3])]
mg = A['margin']; box = [int(max(0, math.floor(box[0] - mg))), int(max(0, math.floor(box[1] - mg))), int(min(W_, math.ceil(box[2] + mg + A['ext_r']))),
                          int(min(H_, math.ceil(box[3] + mg + A['ext_d'])))]
if str(A['box']).strip():                                              # a region fixed by hand (the shadow-safe box: her shadows reach the frame's edges)
    box = [int(float(v)) for v in str(A['box']).split(',')]
TIMES['region_s'] = round(time.time() - tb, 1)
mv = sorted(set(b if isinstance(b, str) else b[0] for b in moving))
bl.log('REGION x %d..%d y %d..%d (%.1f %% of the frame); moving groups: %s' % (box[0], box[2], box[1], box[3], 100 * (box[2] - box[0]) * (box[3] - box[1]) / (W_ * H_), ', '.join(mv)))
json.dump(dict(x0=box[0], y0=box[1], x1=box[2], y1=box[3], width=W_, height=H_, margin=mg, shadow_ext_right=A['ext_r'], shadow_ext_down=A['ext_d'], feather=A['feather'],
               moving_groups=mv, note='pixels, top-left origin; x1, y1 exclusive'), open(f'{OUT}/region.json', 'w'), indent=1)
BORDER = (box[0] / W_, box[2] / W_, 1 - box[3] / H_, 1 - box[1] / H_)


# ---------------------------------------------------------------- render: the plate and the wholes, the regions, the masks
def mask_render(k):
    """Her (with the bag, the mugs and the banana) as seen by the camera, everything else held out: alpha is the mask."""
    mine = set(o.name for o in builds[k]['objs']); held = []
    for o in bpy.data.objects:
        if o.name not in mine and o.type not in ('LIGHT', 'CAMERA', 'EMPTY') and not o.hide_render: o.is_holdout = True; held.append(o)   # (flats are curves)
    tm = time.time(); bl.render(f'{OUT}/mask_k{k}', W_, H_, int(A['mask_spp']), denoise=False, transparent=True, border=BORDER)
    for o in held: o.is_holdout = False
    bpy.context.scene.render.film_transparent = False
    return round(time.time() - tm, 1)


for k in KS:
    show(k); tk = TIMES['per_k'].setdefault(k, {})
    if k in WHOLE:
        tw = time.time(); bl.render(f'{OUT}/whole_k{k}', W_, H_, A['spp']); tk['whole_render_s'] = round(time.time() - tw, 1)
    tr = time.time(); bl.render(f'{OUT}/region_k{k}', W_, H_, A['spp'], border=BORDER); tk['region_render_s'] = round(time.time() - tr, 1)
    if A['mask_spp'] > 0: tk['mask_render_s'] = mask_render(k)
    tk['region_total_s'] = round(tk.get('build_s', 0) + tk['region_render_s'], 1)
    bl.log(f'PICTURE k={k}: build {tk.get("build_s")}s, region render {tk["region_render_s"]}s, mask {tk.get("mask_render_s")}s' + (f', whole {tk["whole_render_s"]}s' if 'whole_render_s' in tk else ''))
# ---------------------------------------------------------------- the composites: each region over the plate, in linear light, then frame 0's finish
if not os.path.exists(f'{OUT}/whole_k{KS[0]}.npz'):                   # (no plate in this run: the regions are laid over an earlier plate elsewhere)
    TIMES['total_s'] = round(time.time() - t_start, 1); json.dump(TIMES, open(f'{OUT}/times.json', 'w'), indent=1); bl.log('TIMES ' + json.dumps(TIMES)); sys.exit(0)
plate = np.load(f'{OUT}/whole_k{KS[0]}.npz')['rgb'].astype(np.float32)
x0, y0, x1, y1 = box; fe = max(1, int(A['feather']))
yy, xx = np.mgrid[y0:y1, x0:x1]; dist = np.minimum(np.minimum(xx - x0, x1 - 1 - xx), np.minimum(yy - y0, y1 - 1 - yy)).astype(np.float32)
dist = np.minimum(np.minimum(np.where(x0 > 0, xx - x0, 1e9), np.where(x1 < W_, x1 - 1 - xx, 1e9)),
                  np.minimum(np.where(y0 > 0, yy - y0, 1e9), np.where(y1 < H_, y1 - 1 - yy, 1e9))).astype(np.float32)   # (no feather at the frame's own edges)
wgt = np.clip((dist + .5) / fe, 0, 1)[..., None]                          # the outer feather of the box blends into the plate
for k in KS:
    reg = np.load(f'{OUT}/region_k{k}.npz')['rgb'].astype(np.float32); comp = plate.copy()
    comp[y0:y1, x0:x1] = reg[y0:y1, x0:x1] * wgt + plate[y0:y1, x0:x1] * (1 - wgt)
    np.savez_compressed(f'{OUT}/comp_k{k}.npz', rgb=comp.astype(np.float16))
    bl.save_png(f'{OUT}/comp_k{k}.png', post.finish(comp))
    msk = np.load(f'{OUT}/mask_k{k}.npz')['alpha'].astype(np.float32)
    bl.save_png(f'{OUT}/mask_k{k}.png', (np.clip(np.repeat(msk[..., None], 3, 2), 0, 1) * 255).astype(np.uint8))
    try: os.remove(f'{OUT}/region_k{k}.png')                            # (the region alone, unfinished, isn't a picture anyone needs)
    except OSError: pass
TIMES['total_s'] = round(time.time() - t_start, 1)
json.dump(TIMES, open(f'{OUT}/times.json', 'w'), indent=1)
bl.log('TIMES ' + json.dumps(TIMES))
