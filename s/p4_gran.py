# THE FRIDAY ROBBER, P4: her motion-test segments at final quality (1080 x 1920, 48 samples, denoised, the calm floor).
#   seg=A1  shot 1, 0.00-4.20 s, frame 0's camera: she breathes, the banana jabs on "banana", the teller's gloves tremble
#   seg=A2  shot 2, 4.20-6.48 s, GC: her little laugh behind her hand (shoulders), the hand down, "Stick 'em up, dear." lip-synced
#   seg=D   33.00-35.07 s, SW: the empty Friday, on her: a breath, her eyes going to his empty dent, her steam thinning
# Poses on twos (picture i at t = start + i/15), each a pure function of i. Pictures that share her pose share one render ("a state").
# One plate per segment (the first picture, whole); every other state is rendered only inside the region that changes (her, before
# and after, plus her shadows) and laid over the plate in linear light; then a per-picture layer where something moves every picture
# (A1: the gloves' region; D: the steam, emission only, over a transparent film). Finished like frame 0.
import sys, os, json, time, math; sys.path.insert(0, os.getcwd())
import numpy as np, bpy
from mathutils import Vector
from jl import bl, post
from d1 import gran, gran_head as GH, gran_body as GB, gran_moves as MV, props as P, fr_scenes_gran as FS
A = bl.args(seg='A1', w=1080, h=1920, spp=48, name='p4', detail=1.0, fur=1.0, feather=16, dry=0, n=0, jab2=0, whole='')
# jab2=1: the bigger jab (P4's fix: the whole upper body leans into it); whole=i,j,...: render only those pictures, whole (no plate)
GH.OPTS.update(brows='arch', fins=True, seat=False)
W_, H_ = A['w'], A['h']; SEG = A['seg']; OUT = f"out/{A['name']}/{SEG}"; os.makedirs(OUT, exist_ok=True)
R = math.radians; F0 = MV.FRAME0; T0 = time.time(); COST = {}


# ---------------------------------------------------------------- the schedules: state(i) (hashable), and the segment's timing
JAB2 = {47: (-.04, 2.0), 48: (-.06, 3.0), 49: (-.01, 0.0), 50: (.08, -4.0), 51: (.115, -6.0), 52: (.09, -5.0), 53: (.05, -3.0), 54: (.02, -1.0)}   # (reach, lean)


def a1_state(i):
    t = i / 15; lvl = int(round(2 - 2 * math.cos(2 * math.pi * t / 1.8)))          # her breath, 5 levels, 1.8 s
    d = {47: -.03, 48: -.05, 49: -.02, 50: .05, 51: .085, 52: .06, 53: .03, 54: .012}.get(i, 0.0)   # the jab: back, out on "ba-NA-na", settle
    if A['jab2']: d = JAB2.get(i, (0.0, 0.0))[0]
    return ('jab', d, lvl) if d else ('b', lvl)


BOUNCE = [0, 2, 1, 2, 1, 0, 0, 0, 1, 0, 0]                                      # A2: the laugh's bounces from the take's loudness (i 0..10)
MOUTH = {14: 'mid', 15: 'mid', 16: 'mid', 17: 'wide', 19: 'open', 20: 'open', 21: 'open', 22: 'wide', 25: 'wide', 26: 'wide', 27: 'mid', 28: 'oo', 29: 'mid'}


def a2_state(i):
    if i <= 10: return ('g', 7, BOUNCE[i])
    if i <= 13: return ('g', {11: 5, 12: 3, 13: 1}[i], 0)
    return ('m', MOUTH.get(i, 'base'))


def d_state(i):
    t = i / 15; lvl = int(round(1 - math.cos(2 * math.pi * t / 2.4)))             # a slow breath, 3 levels
    look = 0 if i < 12 else 1 if i == 12 else 2 if i < 16 else min(i - 13, 6)      # her eyes go first (12-15), then her head (16-19)
    return ('d', look, lvl)


SEGS = dict(A1=(0.00, 63, a1_state), A2=(4.20, 35, a2_state), D=(33.00, 32, d_state))
START, N, STATE = SEGS[SEG]
if A['n']: N = int(A['n'])
STATES = [STATE(i) for i in range(N)]
BASE = ('m', 'base') if SEG == 'A2' else STATES[0]               # A2's plate: her hand down, the grin (the lip sync changes only her head)


# ---------------------------------------------------------------- her, per state (gran_body.build with reuse)
def a_kwargs(k, lift=0.0, sink=0.0, nod=0.0, reach=0.0, lean=0.0):
    p = MV.giggle(k); kw = MV.frame0_kwargs(p, A['detail'], A['fur'])
    el, wr, aim = MV.gun_arm(F0['reach'] + reach, F0['rise'] + .3 * reach, F0['yaw']); kw['gun'] = dict(el=el, wr=wr, aim=aim, back=(0, 0, 1.0))
    arms = dict(p['arms']); arms['lift'] = GB.POSES['rob']['lift'] + lift; arms['lean'] = GB.POSES['rob']['lean'] - 120 * lift + lean; kw['arms'] = arms
    kw['neck_off'] = tuple(np.array(p['neck_off']) + [0, 0, -sink]); kw['headrot'] = tuple(np.array(p['headrot']) + [nod, 0, 0])
    return p['E'], kw


ROB_E = MV.giggle(0)['E']
MOUTHS = dict(base={}, mid=dict(open=.14, wide=.05), wide=dict(open=.20, wide=.35), open=dict(open=.36, wide=.05), oo=dict(open=.14, wide=-.35, purse=.60))
SEEN = {}


def build_state(st, info):
    if SEG == 'A1':
        kind = st[0]; lvl = st[-1]; E, kw = a_kwargs(0, lift=.010 * lvl / 4, reach=st[1] if kind == 'jab' else 0.0, lean=next((v[1] for v in JAB2.values() if A['jab2'] and kind == 'jab' and v[0] == st[1]), 0.0))
    elif SEG == 'A2':
        if st[0] == 'g': E, kw = a_kwargs(st[1], lift=.012 * st[2], sink=.006 * st[2], nod=2.5 * st[2])
        else: E, kw = a_kwargs(0); E = dict(ROB_E, **MOUTHS[st[1]])
    if SEG in ('A1', 'A2'):
        root, info = GB.build(E, 'rob', m=HM, reuse=info, **kw)
        root.location = (F0['hx'], F0['hy'], 0); root.rotation_euler = (0, 0, R(F0['yaw']))
    else:
        look, lvl = st[1], st[2]
        g0, g1 = np.array([0.0, -.04]), np.array([-.20, -.22]); h0, h1 = np.array([-6.0, 3, 8]), np.array([10.0, 0, -38])
        ge = 0.0 if look == 0 else .5 if look == 1 else 1.0; he = MV.ease(max(look - 2, 0) / 4.0, 1.0)
        E = GH.expr('wait', gaze=tuple(g0 + (g1 - g0) * ge)); hr = tuple(h0 + (h1 - h0) * he)
        arms = dict(lift=.008 * lvl / 2, lean=GB.POSES['sit']['lean'] - 1.0 * lvl / 2)
        root, info = FS.sit_her(ST, A, E, hr, arms=arms); info = ST['her']
    bpy.context.view_layer.update(); FS.lens_glass(); return root, info


# ---------------------------------------------------------------- the camera's projection, the region of what changed
def points(o):
    mw = np.array(o.matrix_world)
    try:
        if o.type == 'MESH':
            dg = bpy.context.evaluated_depsgraph_get(); ev = o.evaluated_get(dg); me = ev.to_mesh(); n = len(me.vertices)
            co = np.empty(n * 3, np.float32); me.vertices.foreach_get('co', co); ev.to_mesh_clear(); co = co.reshape(-1, 3)[::7]
        elif o.type == 'CURVES':
            at_ = o.data.attributes['position'].data; co = np.empty(len(at_) * 3, np.float32); at_.foreach_get('vector', co); co = co.reshape(-1, 3)[::11]
        else: return None
    except Exception:
        co = np.array([tuple(c) for c in o.bound_box], np.float32)
    if len(co) == 0: return None
    return co.astype(float) @ mw[:3, :3].T + mw[:3, 3]


def project(Pw):
    d = np.asarray(Pw, float) - CAMP; z = d @ FW; return np.stack([W_ / 2 + FPX * (d @ RT) / z, H_ / 2 - FPX * (d @ UP) / z], 1)


def bounds(objs):
    b = [1e9, 1e9, -1e9, -1e9]
    for o in objs:
        if o.hide_render: continue
        pw = points(o)
        if pw is None: continue
        q = project(pw); b = [min(b[0], q[:, 0].min()), min(b[1], q[:, 1].min()), max(b[2], q[:, 0].max()), max(b[3], q[:, 1].max())]
    return b


def union(*bs):
    bs = [b for b in bs if b is not None and b[0] < b[2]]
    if not bs: return [0, 0, W_, H_]
    return [min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)]


def clip_box(b, mg, ext=(0, 0, 0, 0)):
    return [int(max(0, math.floor(b[0] - mg - ext[0]))), int(max(0, math.floor(b[1] - mg - ext[1]))), int(min(W_, math.ceil(b[2] + mg + ext[2]))), int(min(H_, math.ceil(b[3] + mg + ext[3])))]


def her_objs(root): return [root] + list(root.children_recursive)


def border(b): return (b[0] / W_, b[2] / W_, 1 - b[3] / H_, 1 - b[1] / H_)


def share(b): return round((b[2] - b[0]) * (b[3] - b[1]) / (W_ * H_), 4)


def render(path, b=None, spp=None, **k):
    if A['dry']: bl.log('RENDER (dry)', path, b); return 0.0
    t = time.time(); bl.render(path, W_, H_, spp or A['spp'], border=border(b) if b else None, **k); return round(time.time() - t, 1)


# ---------------------------------------------------------------- the set, her at the plate's pose, the lights (fixed: from the plate's pose)
bl.reset(); tset = time.time()
if SEG in ('A1', 'A2'):
    ST = FS.bank_set(A, fuzz=2400); HM = ST['hm']; pm = ST['pm']
    gm = bpy.data.materials.get('p_glove')                                  # frame 0's gloves, a little greyer than her face
    if gm is not None:
        nt = gm.node_tree; pb = next((n for n in nt.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled'), None)
        if pb is not None and pb.inputs['Base Color'].links:
            src = pb.inputs['Base Color'].links[0].from_socket; mx_ = nt.nodes.new('ShaderNodeMix'); mx_.data_type = 'RGBA'; mx_.blend_type = 'MULTIPLY'
            mx_.inputs[0].default_value = 1.0; nt.links.new(src, mx_.inputs[6]); mx_.inputs[7].default_value = (F0['glove'],) * 3 + (1,); nt.links.new(mx_.outputs[2], pb.inputs['Base Color'])
else:
    ST = FS.steps_set(A); HM = ST['hm']; pm = ST['pm']; FS.two_mugs(ST, steam_his=0.0, steam_hers=0.0)
COST['set_s'] = round(time.time() - tset, 1)
tb = time.time(); root, info = build_state(BASE, None); COST['base_build_s'] = round(time.time() - tb, 1)
gran.wool_switch(HM)('rasp')
face = FS.face_of(info, (-.33, -1.12, 1.62))


def wpos(o, fb):
    try:
        v = np.array(o.matrix_world.translation, float)
        if v.shape == (3,): return v
    except Exception:
        pass
    return np.asarray(fb, float)


def centre(objs, fb):
    if A['dry']: return np.asarray(fb, float)
    pts = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
    return np.array(sum(pts, Vector()) / len(pts)) if pts else np.asarray(fb, float)


if SEG in ('A1', 'A2'):                                                       # frame 0's light, as s/gran_frame0.py lights it
    HER = np.array([F0['hx'], F0['hy'], 0]); bag = wpos(info['bag'], face + [-.4, .05, -1.1]) + np.array([0, 0, .30])
    banc = centre([o for o in bpy.data.objects if o.name.startswith('gran_banana')], face + [.5, 0, 0]); bunc = centre([o for o in bpy.data.objects if o.name.startswith('g_bun')], face + [-.1, .1, .3])
    bl.light('SPOT', tuple(face + np.array([-1.5, -3.6, 1.9])), tuple(face), 1100, bl.kelvin(4100), .14, spot=10, blend=.55, name='face_key')
    bl.light('SPOT', (-1.6, -9.8, 6.2), tuple(HER + [.05, 0, .95]), 4200, bl.kelvin(4300), .16, spot=17, blend=.35, name='follow')
    bl.light('SPOT', (-.2, -.9, 5.6), (-.1, 2.75, 1.5), 380, (1, .50, .42), .5, spot=58, blend=1.0, name='glow_curtain')
    bl.light('AREA', (-3.0, -4.6, 2.6), tuple(face), 60, bl.kelvin(4200), 1.2, name='side_fill')
    bl.light('AREA', (1.9, 2.0, 4.4), tuple(face), 170, bl.kelvin(4600), 1.0, name='rim_cool')
    rr = bl.light('AREA', (-2.4, 2.0, 2.9), tuple(face), 130, (1, .36, .22), .9, name='rim_red'); rr.visible_glossy = False
    bl.light('SPOT', tuple(banc + np.array([.25, 1.6, 1.5])), tuple(banc), 260, bl.kelvin(5200), .10, spot=9, blend=.5, name='banana_rim')
    bl.light('SPOT', tuple(bunc + np.array([-.9, 1.4, 1.3])), tuple(bunc), 220, bl.kelvin(5600), .10, spot=10, blend=.5, name='bun_rim')
    mf = bl.light('AREA', tuple(bag + np.array([-.55, -.75, .9])), tuple(bag), 22, bl.kelvin(4600), .9, name='bag_fill'); mf.visible_glossy = False
    ls = bl.light('AREA', tuple(bag + np.array([.10, -.70, -.12])), tuple(bag), 12, bl.kelvin(5200), .9, size_y=.05, name='low_strip'); ls.visible_diffuse = False
    if SEG == 'A1':
        CAMP, TGT, LENS = np.array([F0['cx'], F0['cy'], F0['cz']]), np.array([F0['tx'], 0.0, F0['tz']]), F0['lens']; cam = FS.camera(CAMP, TGT, LENS, focus=tuple(face), fstop=F0['fstop'])
    else:
        bl.light('SPOT', tuple(face + np.array([2.2, -.9, .6])), tuple(face), 380, bl.kelvin(4400), .3, name='gc_fill')   # (P3's GC: light from the camera's side)
        loc, tgt, LENS = FS.gc_camera(face); CAMP, TGT = np.array(loc), np.array(tgt); cam = FS.camera(CAMP, TGT, LENS, focus=tuple(face), fstop=4.0)
else:
    FS.lights(face, follow=np.array([0, -.3, .9]), warm=.8)
    loc, tgt, LENS = FS.CAMS['SW']; CAMP, TGT = np.array(loc), np.array(tgt); cam = FS.camera(CAMP, TGT, LENS)
FW = (TGT - CAMP) / np.linalg.norm(TGT - CAMP); RT = np.cross(FW, (0, 0, 1)); RT /= np.linalg.norm(RT); UP = np.cross(RT, FW); FPX = W_ * LENS / 24
B_BODY0 = bounds(her_objs(root)); B_HEAD0 = bounds(her_objs(info['head']))


# ---------------------------------------------------------------- the per-picture layers
GLOVES = [o for o in bpy.data.objects if o.name.startswith('glove_up') and o.parent is None] if SEG == 'A1' else []
G_REST = {o.name: tuple(o.rotation_euler) for o in GLOVES}


def gloves_at(i):
    """The teller's gloves tremble: each a small rotation about its own origin, a pure function of i (0 at the plate)."""
    for j, o in enumerate(GLOVES):
        r0 = G_REST[o.name]; t = i / 15; a = 0.0 if i == 0 else 1.0
        o.rotation_euler = (r0[0] + a * R(1.3) * math.sin(2 * math.pi * 5.3 * t + j * 1.7), r0[1] + a * R(1.0) * math.sin(2 * math.pi * 4.1 * t + j * 2.9 + 1.0),
                            r0[2] + a * R(1.6) * math.sin(2 * math.pi * 3.7 * t + j * .6 + 2.0))
    bpy.context.view_layer.update()


if SEG == 'A1':
    GBOX = clip_box(bounds([o for o in bpy.data.objects if o.name.startswith(('glove_up', 'sleeve_t', 'cuff_t'))]), 45)
STEAM = None
if SEG == 'D':
    mroot = bpy.data.objects['k_mug_hers']; hh = P.HERS['h']; zt = hh - .036; rr_ = P.mug_profile(P.HERS['r'], hh)[2](zt) * .7
    mw = wpos(mroot, FS.MUG_HERS); GRID = P.LightGrid(mw + [-.3, -.3, .15], mw + [.3, .3, 1.0], CAMP); SMAT = P.steam_anim_mat()
    STEAM = dict(root=mroot, base=(0.0, 0.0, zt), rr=rr_)


def steam_layer(i, path):
    """Her steam at picture i, thinning (dens .85 -> .45 over the segment), alone: everything else held out, over a transparent film."""
    t = START + i / 15; dens = .85 - .40 * i / max(N - 1, 1)
    if A['dry']: return [0, 0, 10, 10], 0.0
    objs = P.mug_steam(STEAM['root'], STEAM['base'], STEAM['rr'], 8, (-.03, .05), t, dens, GRID, SMAT, name='lay_steam')
    bpy.context.view_layer.update(); b = clip_box(bounds(objs), 12); held = []
    for o in bpy.data.objects:
        if not o.name.startswith('lay_steam') and o.type not in ('LIGHT', 'CAMERA', 'EMPTY') and not o.hide_render: o.is_holdout = True; held.append(o)
    s = render(path, b, spp=16, transparent=True, denoise=False)
    for o in held: o.is_holdout = False
    bpy.context.scene.render.film_transparent = False
    for o in objs: bpy.data.objects.remove(o, do_unlink=True)
    return b, s


# ---------------------------------------------------------------- render: the plate, each state's region, each picture's layer
if str(A['whole']).strip():                                                   # the fix round: listed pictures only, whole
    out = []
    for i in [int(v) for v in str(A['whole']).split(',')]:
        tb = time.time(); root, info = build_state(STATES[i], info); bs = round(time.time() - tb, 1); gloves_at(i) if SEG == 'A1' else None
        rs = render(f'{OUT}/p{i:03d}'); out.append(dict(i=i, t=round(START + i / 15, 4), file=f'p{i:03d}.png', build_s=bs, render_s=rs, region_share=1.0))
        bl.log(f'WHOLE {i} {STATES[i]}: build {bs}s, render {rs}s')
        try: os.remove(f'{OUT}/p{i:03d}.npz')
        except OSError: pass
    json.dump(out, open(f'{OUT}/whole.json', 'w'), indent=1); sys.exit(0)
gloves_at(0)
COST['plate_render_s'] = render(f'{OUT}/plate'); bl.log(f'PLATE {COST["plate_render_s"]}s')
order = [BASE]
for s_ in STATES:
    if s_ not in order: order.append(s_)
REG, PIC = {}, {}
for s_ in order:
    tb = time.time()
    if s_ != BASE: root, info = build_state(s_, info)
    bs = round(time.time() - tb, 1) if s_ != BASE else 0.0; rs = 0.0; box = None
    if s_ != BASE:
        if SEG == 'A2' and s_[0] == 'm':
            box = clip_box(union(bounds(her_objs(info['head'])), B_HEAD0), 40)
        else:
            box = clip_box(union(bounds(her_objs(root)), B_BODY0), {'A1': 60, 'A2': 90, 'D': 110}[SEG], (0, 0, 120, 60) if SEG == 'D' else (0, 0, 0, 0))
            if SEG == 'A1': box = [min(box[0], 14), min(box[1], 580), W_, H_]          # P2's shadow-following region: her shadows reach the frame's edges
        if SEG == 'A1': gloves_at(order and STATES.index(s_))
        rs = render(f'{OUT}/st{order.index(s_):02d}', box)
    REG[s_] = dict(idx=order.index(s_), box=box, build_s=bs, render_s=rs)
    bl.log(f'STATE {order.index(s_)} {s_}: build {bs}s, render {rs}s, region {box} ({share(box) if box else 0})')
    for i, si in enumerate(STATES):
        if si != s_: continue
        lay = None
        if SEG == 'A1':
            gloves_at(i); lr = render(f'{OUT}/lay{i:03d}', GBOX); lay = dict(box=GBOX, render_s=lr)
        elif SEG == 'D':
            lb, lr = steam_layer(i, f'{OUT}/lay{i:03d}'); lay = dict(box=lb, render_s=lr)
        PIC[i] = lay
COST['states'] = len(order); COST['regions_rendered'] = len(order) - 1


# ---------------------------------------------------------------- the composites, in linear light, then frame 0's finish
def feather(b, fe):
    x0, y0, x1, y1 = b; yy, xx = np.mgrid[y0:y1, x0:x1]
    dist = np.minimum(np.minimum(np.where(x0 > 0, xx - x0, 1e9), np.where(x1 < W_, x1 - 1 - xx, 1e9)), np.minimum(np.where(y0 > 0, yy - y0, 1e9), np.where(y1 < H_, y1 - 1 - yy, 1e9)))
    return np.clip((dist + .5) / fe, 0, 1)[..., None].astype(np.float32)


timing, costs, files = [], [], {}
if not A['dry']:
    plate = np.load(f'{OUT}/plate.npz')['rgb'].astype(np.float32); cache = {}
    for i, s_ in enumerate(STATES):
        r_ = REG[s_]; lay = PIC.get(i)
        key = (s_, i if lay else None)
        if key in files: fn = files[key]
        else:
            comp = plate.copy()
            if r_['box']:
                b = r_['box']; reg = cache.get(r_['idx'])
                if reg is None: reg = cache[r_['idx']] = np.load(f"{OUT}/st{r_['idx']:02d}.npz")['rgb'].astype(np.float32)
                w = feather(b, A['feather']); comp[b[1]:b[3], b[0]:b[2]] = reg[b[1]:b[3], b[0]:b[2]] * w + comp[b[1]:b[3], b[0]:b[2]] * (1 - w)
            if lay:
                b = lay['box']; z = np.load(f'{OUT}/lay{i:03d}.npz'); L = z['rgb'].astype(np.float32)
                if SEG == 'D':
                    a = z['alpha'].astype(np.float32)[..., None]; comp[b[1]:b[3], b[0]:b[2]] = L[b[1]:b[3], b[0]:b[2]] + (1 - a[b[1]:b[3], b[0]:b[2]]) * comp[b[1]:b[3], b[0]:b[2]]
                else:
                    w = feather(b, 10); comp[b[1]:b[3], b[0]:b[2]] = L[b[1]:b[3], b[0]:b[2]] * w + comp[b[1]:b[3], b[0]:b[2]] * (1 - w)
            fn = files[key] = f'p{i:03d}.png'; bl.save_png(f'{OUT}/{fn}', post.finish(comp))
        timing.append(dict(i=i, t=round(START + i / 15, 4), file=fn))
        first = REG[s_]['idx'] is not None and all(STATES[j] != s_ for j in range(i))
        costs.append(dict(i=i, file=fn, state=REG[s_]['idx'], build_s=r_['build_s'] if first else 0.0, render_s=(r_['render_s'] if first else 0.0) + (lay['render_s'] if lay else 0.0),
                          region_share=(share(r_['box']) if first and r_['box'] else 0.0), layer_share=share(lay['box']) if lay else 0.0))
    for f in os.listdir(OUT):                                                  # only the finished pictures leave the runner
        if f.endswith('.npz') or (f.startswith(('st', 'lay', 'plate')) and f.endswith('.png')): os.remove(f'{OUT}/{f}')
COST['total_s'] = round(time.time() - T0, 1)
json.dump(timing, open(f'{OUT}/timing.json', 'w'), indent=1)
json.dump(dict(summary=COST, pictures=costs), open(f'{OUT}/costs.json', 'w'), indent=1)
bl.log('COST ' + json.dumps(COST))
