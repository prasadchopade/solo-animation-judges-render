# THE FRIDAY ROBBER, P5: her shots of the film, by P4's method (s/p4_gran.py): 1080 x 1920, 48 samples, denoised, the calm floor;
# one plate per shot, each other state of her (and him) only inside the region that changed, laid over the plate in linear light;
# the steam as its own layer per picture (emission only, over a transparent film); held states reused; finished like frame 0.
#   set=bank  shots=s04         the counter from above: her hand pushes the notes back
#   set=steps shots=s05,s20,s24  the steps wide (s05: the 2D slide is added afterwards, over s04's last picture); she sets his mug down
#   set=steps shots=s06,s07      the two-shot, his line; her close, her line, his mug held out
#   set=stage shots=s17          the curtsy, three-quarter
import sys, os, json, time, math; sys.path.insert(0, os.getcwd())
import numpy as np, bpy
from mathutils import Vector
from jl import bl, post, sdf as S, mats as M
from d1 import gran_head as GH, gran_body as GB, gran_moves as MV, props as P, fr_scenes_gran as FS
A = bl.args(set='steps', shots='s05,s20', w=1080, h=1920, spp=48, name='p5', detail=1.0, fur=1.0, feather=16, dry=0)
GH.OPTS.update(brows='arch', fins=True, seat=False)
W_, H_ = A['w'], A['h']; R = math.radians; T0 = time.time()
ease = lambda u: (lambda v: v * v * (3 - 2 * v))(min(max(u, 0.0), 1.0))

# ---------------------------------------------------------------- the schedules (pure functions of i)
S06_M = ['mid', 'mid', 'wide', 'base', 'base', 'mid', 'base', 'base', 'base', 'base', 'base', 'wide', 'open', 'wide', 'mid', 'open', 'mid', 'wide', 'mid', 'open', 'wide',
         'mid', 'mid', 'wide', 'wide', 'open', 'wide', 'wide', 'mid', 'wide', 'open', 'wide', 'wide', 'mid', 'mid'] + ['base'] * 7      # o01_silent's loudness
S07_M = ['wide', 'mid', 'base', 'mid', 'wide', 'mid', 'mid', 'open', 'open', 'wide', 'open', 'mid', 'wide', 'open', 'wide', 'wide', 'mid', 'mid', 'base', 'base']   # g02_trouble
breath3 = lambda t, per=2.4: int(round(1 - math.cos(2 * math.pi * t / per)))
SHOTS = dict(
    s04=dict(start=7.41, n=14, state=lambda i: ('push', round(ease((i - 2) / 7.0), 3), 1 if i >= 11 else 0)),
    s05=dict(start=8.30, n=24, state=lambda i: ('sit', 0, breath3(i / 15))),
    s20=dict(start=31.05, n=30, state=lambda i: ('sit', 0, breath3(i / 15 + 1.2))),
    s06=dict(start=9.88, n=42, state=lambda i: ('two', S06_M[i]), base=('two', 'base')),
    s07=dict(start=12.66, n=20, state=lambda i: ('hc', min(i, 3), S07_M[i]), base=('hc', 3, 'base')),
    s17=dict(start=28.80, n=15, state=lambda i: ('cu', int(round(3 * math.sin(math.pi * i / 14))))),
    s24=dict(start=37.80, n=11, state=lambda i: ('sl', min(max(i - 3, 0), 7))))
MOUTHS = dict(base={}, mid=dict(open=.14, wide=.05), wide=dict(open=.20, wide=.35), open=dict(open=.36, wide=.05), oo=dict(open=.14, wide=-.35, purse=.60))
HIS_M = dict(base={}, mid=dict(open=.14, wide=.05, press=0.0), wide=dict(open=.20, wide=.35, press=0.0), open=dict(open=.34, wide=.05, press=0.0))


# ---------------------------------------------------------------- the camera's projection, regions (as P4)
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


CAMV = {}


def set_cam(loc, tgt, lens, **k):
    loc, tgt = np.asarray(loc, float), np.asarray(tgt, float); cam = FS.camera(loc, tgt, lens, **k)
    fw = (tgt - loc) / np.linalg.norm(tgt - loc); rt = np.cross(fw, (0, 0, 1)); rt /= np.linalg.norm(rt); CAMV.update(p=loc, f=fw, r=rt, u=np.cross(rt, fw), fpx=W_ * lens / 24); return cam


def project(Pw):
    d = np.asarray(Pw, float) - CAMV['p']; z = d @ CAMV['f']; return np.stack([W_ / 2 + CAMV['fpx'] * (d @ CAMV['r']) / z, H_ / 2 - CAMV['fpx'] * (d @ CAMV['u']) / z], 1)


def bounds(objs):
    b = [1e9, 1e9, -1e9, -1e9]
    for o in objs:
        if o is None or o.hide_render: continue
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


def tree(o): return [o] + list(o.children_recursive) if o is not None else []


def by_prefix(pre): return [o for o in bpy.data.objects if o.name.startswith(pre)]


def border(b): return (b[0] / W_, b[2] / W_, 1 - b[3] / H_, 1 - b[1] / H_)


def share(b): return round((b[2] - b[0]) * (b[3] - b[1]) / (W_ * H_), 4) if b else 0.0


def render(path, b=None, spp=None, **k):
    if A['dry']: return 0.0
    t = time.time(); bl.render(path, W_, H_, spp or A['spp'], border=border(b) if b else None, **k); return round(time.time() - t, 1)


def wpos(o, fb):
    try:
        v = np.array(o.matrix_world.translation, float)
        if v.shape == (3,): return v
    except Exception:
        pass
    return np.asarray(fb, float)


# ---------------------------------------------------------------- steam, its own layer
SMAT = None


def steam_src(obj, which, dens):
    """A mug's steam source: its root object, the tea's middle in its own space, the plume's radius, and how dense."""
    kw = P.HIS if which == 'his' else P.HERS; h = kw['h']; zt = h - .036
    return dict(root=obj, base=(0.0, 0.0, zt), rr=P.mug_profile(kw['r'], h)[2](zt) * .7, seed=7 if which == 'his' else 8, dens=dens)


def steam_layer(srcs, t, path):
    global SMAT
    if A['dry'] or not srcs: return None, 0.0
    SMAT = SMAT or P.steam_anim_mat(); objs = []
    for s_ in srcs:
        if 'grid' not in s_:
            mw = wpos(s_['root'], (0, 0, 0)); s_['grid'] = P.LightGrid(mw + [-.3, -.3, .1], mw + [.3, .3, 1.0], CAMV['p'])
        d = s_['dens'](t) if callable(s_['dens']) else s_['dens']
        objs += P.mug_steam(s_['root'], s_['base'], s_['rr'], s_['seed'], (-.03, .05), t, d, s_['grid'], SMAT, name='lay_steam')
    bpy.context.view_layer.update(); b = clip_box(bounds(objs), 12); held = []
    for o in bpy.data.objects:
        if not o.name.startswith('lay_steam') and o.type not in ('LIGHT', 'CAMERA', 'EMPTY') and not o.hide_render: o.is_holdout = True; held.append(o)
    s = render(path, b, spp=16, transparent=True, denoise=False)
    for o in held: o.is_holdout = False
    bpy.context.scene.render.film_transparent = False
    for o in objs: bpy.data.objects.remove(o, do_unlink=True)
    return b, s


# ---------------------------------------------------------------- the sets
bl.reset(); ST = None; COST = dict(set=A['set'], shots={})
if A['set'] == 'bank':
    ST = FS.bank_set(A); HM = ST['hm']
elif A['set'] == 'steps':
    ST = FS.steps_set(A); HM = ST['hm']
else:
    ST = FS.stage_set(A); HM = ST['hm']
COST['set_s'] = round(time.time() - T0, 1)
HER = dict(root=None, info=None)


def her_sit(E, hr, arms=None):
    root, info = FS.sit_her(ST, A, E, hr, arms=arms); HER.update(root=root, info=ST['her']); return root, ST['her']


# ---------------------------------------------------------------- the shots: build(state) -> (objects whose region counts, kind), layers(i)
CI = {}


def s04_build(st):
    """The counter from above: the stack and her hand slide forward together (pushing it back to the teller), then her hand lifts."""
    if not CI:
        FS.key_CI(ST, A)                                                   # P3's insert: notes, band, hand, sleeve, banana, its lights and camera
        CI['objs'] = by_prefix(('ci_note', 'ci_band', 'ci_hand', 'ci_sleeve')); CI['rest'] = {o.name: tuple(o.location) for o in CI['objs']}
    u, lift = st[1], st[2]
    for o in CI['objs']:
        x, y, z = CI['rest'][o.name]; hand = o.name.startswith(('ci_hand', 'ci_sleeve'))
        o.location = (x + .02 * u, y + .16 * u - (.03 * lift if hand else 0), z + (.035 * lift if hand else 0))
    bpy.context.view_layer.update(); return CI['objs'], []


def sw_build(st):
    E = GH.expr('wait', gaze=(0.0, -.04)); lvl = st[2]
    root, info = her_sit(E, (-6, 3, 8), arms=dict(lift=.008 * lvl / 2, lean=GB.POSES['sit']['lean'] - 1.0 * lvl / 2)); return tree(root), []


def s06_build(st):
    from d1 import officer as O, officer_head as OH
    if HER['root'] is None or CI.get('s06_her') is None:
        her_sit(GH.expr('tease', gaze=(-.30, -.02)), (-4, 3, -32)); CI['s06_her'] = 1
    FS.clear(('officer_sit', 'o_'))
    hr, hi = O.sit(OH.expr('halflaugh', **HIS_M[st[1]]), pose='sit_mug', outfit='duty', cap=True, steam_k=0.0, pm=ST['pm'], detail=A['detail'], fur=A['fur'])
    hr.parent = ST['steps']; bpy.context.view_layer.update(); CI['him'] = hi
    return [], tree(hi['head'])


HAND0, HAND_OUT = (-.40, -.34, .84), FS.HAND_OUT


def s07_build(st):
    k, mouth = st[1], st[2]; e = ease(k / 3.0); wr_t = np.array(HAND0) + (np.array(HAND_OUT) - np.array(HAND0)) * e
    sh = np.array([-.29, .045, 1.005]); el, wr = MV.ik(sh, wr_t, MV.unit([-.3, .4, -1.0]), MV.L1, MV.L2)
    arms = {'r': (tuple(el), tuple(wr), 'open', (-.55, -.80, .05), (0, 0, 1))}
    E = dict(GH.expr('tease', gaze=(-.18, -.05)), **MOUTHS[mouth])
    root, info = her_sit(E, (-4, 3, -28), arms=arms)
    Y = MV.unit([-.55, -.80, .05]); pc = FS.body_point(FS.SIT_LOC, 0, np.array(wr) + Y * .085) + np.array([0, 0, .030])
    FS.clear(('k_mug_his',)); m_ = FS.mug(ST['pm'], 'k_mug_his', pc, 'his', yaw=-60, steam=0.0); CI['hand_mug'] = m_
    return tree(root) + tree(m_), tree(info['head'])


def s17_build(st):
    lvl = st[1]; hr = np.array(GH.POSE['curtsy'], float) + [6.0 * lvl / 3, 0, -FS.CU_YAW]
    root, info = FS.her(HM, GH.expr('tease'), 'curtsy', FS.CU_LOC, FS.CU_YAW, A, reuse=ST['her'], headrot=tuple(hr), arms=dict(lift=GB.POSES['curtsy']['lift'] - .035 * lvl / 3))
    ST['her'] = info; HER.update(root=root, info=info); return tree(root), []


def s24_build(st):
    """She has set his mug in the dent (her hand round it, bent over), then straightens and turns to go; the mug stays."""
    k = st[1]; e = ease(k / 7.0); lean = FS.SL_LEAN + (-8.0 - FS.SL_LEAN) * e
    dent = FS.STEPS_AT + FS.HIS_DENT; mc = dent + np.array([.02, 0, .15])
    wr0 = FS.world_to_body(FS.SL_LOC, FS.SL_YAW, mc + np.array([.14, -.04, .02]))
    piv = np.array([0, .03, .62]); a = R(-lean); U = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    shr = piv + U @ (np.array([-.29, .045, 1.005]) - piv); shl = piv + U @ (np.array([.29, .045, 1.005]) - piv)
    hang_r = shr + np.array([-.05, -.10, -.50]); wr = wr0 + (hang_r - wr0) * min(1.0, e * 1.4)   # the hand leaves the mug as she rises
    r = FS.bent_arm('r', wr, lean, pole=(-.8, .3, -.5), fy=(.2, -.8, -.5) if e < .3 else (0, -.2, -1), fc=(1, 0, 0), hand='hold' if e < .3 else 'rest')
    l = FS.bent_arm('l', shl + np.array([.05, -.10, -.50]), lean, pole=(.6, .3, -.4), fy=(0, -.2, -1), fc=(-1, .15, 0), hand='rest')
    yaw = FS.SL_YAW - 25.0 * max(0.0, (k - 4) / 3.0)                       # and turns to go
    root, info = FS.her(HM, GH.expr('wait', gaze=(0.0, -.35 + .3 * e)), 'stand', FS.SL_LOC, yaw, A, reuse=ST['her'], headrot=(18 - 16 * e, 0, 0),
                        arms={'r': r, 'l': l, 'lean': lean, 'bag': None})
    ST['her'] = info; HER.update(root=root, info=info); return tree(root), []


def shot_setup(name):
    """Props, lights and camera for a shot, at its first state (built by the caller); returns the steam sources."""
    FS.clear(('k_mug',)); his = None
    if name in ('s05', 's20'):
        FS.mug(ST['pm'], 'k_mug_his', FS.MUG_HIS, 'his', yaw=-150, steam=0.0); FS.mug(ST['pm'], 'k_mug_hers', FS.MUG_HERS, 'hers', yaw=-30, steam=0.0)
    elif name in ('s06', 's07'):
        FS.mug(ST['pm'], 'k_mug_hers', FS.MUG_HERS, 'hers', yaw=-30, steam=0.0)
    elif name == 's24':
        FS.mug(ST['pm'], 'k_mug_his', FS.STEPS_AT + FS.HIS_DENT + np.array([.02, 0, 0]), 'his', yaw=-100, steam=0.0)
    return his


def lights_for(name, face):
    if name in ('s05', 's20'): FS.lights(face, follow=np.array([0, -.3, .9]), warm=.8); return set_cam(*FS.CAMS['SW'])
    if name == 's06': FS.lights(face + np.array([-.45, 0, 0]), follow=np.array([0, -.3, .9])); return set_cam(*FS.CAMS['S2'])
    if name == 's07': FS.lights(face, follow=face - np.array([.2, 0, .5])); return set_cam(*FS.CAMS['HC'], focus=tuple(face), fstop=4.5)
    if name == 's17': FS.lights(face, follow=np.array([0, -.8, .8])); return set_cam(*FS.CAMS['CU'])
    if name == 's24':
        mc = FS.STEPS_AT + FS.HIS_DENT + np.array([.02, 0, .15])
        FS.lights(face, follow=mc, extra=[('SPOT', mc + np.array([.8, -1.4, 1.6]), mc, 300, bl.kelvin(4300), .2)]); return set_cam(*SL_WIDE)
    return None                                                            # s04: key_CI made its own


def kind(name, s_, base):
    """Which region a state needs against the plate: (head or body, margin, extension)."""
    if name == 's06': return 'head', 40, (20, 20, 40, 40)
    if name == 's07' and s_[1] == base[1]: return 'head', 40, (20, 20, 40, 40)
    if name == 's04': return 'body', 40, (40, 40, 60, 60)
    return 'body', 110 if name in ('s05', 's20') else 90, (0, 0, 120, 60)


SL_WIDE = ((1.60, -1.55, 1.50), (-.40, -.45, .95), 26.0)                # P5's fix: P3's SL cut her head off as she rose


BUILD = dict(s04=s04_build, s05=sw_build, s20=sw_build, s06=s06_build, s07=s07_build, s17=s17_build, s24=s24_build)


def steam_for(name):
    o = bpy.data.objects.get
    if name == 's05': return [steam_src(o('k_mug_hers'), 'hers', .95), steam_src(o('k_mug_his'), 'his', .90)]
    if name == 's20': return [steam_src(o('k_mug_hers'), 'hers', lambda t: 1.0 - .15 * min(max((t - 31.05) / 1.95, 0), 1))]
    if name == 's06': return [steam_src(o('k_mug_hers'), 'hers', .95)] + ([steam_src(CI['him']['mug'], 'his', 1.0)] if CI.get('him') and CI['him'].get('mug') else [])
    if name == 's07': return [steam_src(o('k_mug_hers'), 'hers', .95), steam_src(o('k_mug_his'), 'his', 1.0)]
    return []


def feather(b, fe):
    x0, y0, x1, y1 = b; yy, xx = np.mgrid[y0:y1, x0:x1]
    dist = np.minimum(np.minimum(np.where(x0 > 0, xx - x0, 1e9), np.where(x1 < W_, x1 - 1 - xx, 1e9)), np.minimum(np.where(y0 > 0, yy - y0, 1e9), np.where(y1 < H_, y1 - 1 - yy, 1e9)))
    return np.clip((dist + .5) / fe, 0, 1)[..., None].astype(np.float32)


# ---------------------------------------------------------------- each shot: the plate, each state's region, each picture's steam, the composites
for name in [s for s in str(A['shots']).split(',') if s]:
    sh = SHOTS[name]; OUT = f"out/{A['name']}/{name}"; os.makedirs(OUT, exist_ok=True); ts = time.time(); C = dict(states={})
    STATES = [sh['state'](i) for i in range(sh['n'])]; BASE = sh.get('base', STATES[0]); order = [BASE] + [s for k, s in enumerate(STATES) if s != BASE and s not in STATES[:k]]
    shot_setup(name)
    tb = time.time(); ob0, oh0 = BUILD[name](BASE); C['base_build_s'] = round(time.time() - tb, 1)
    face = FS.face_of(HER['info'], (.47, -.32, 1.66)) if HER['info'] is not None else np.array([.5, .8, 1.5])
    cam = lights_for(name, face)
    if cam is None: loc, tgt, lens = FS.CAMS['CI']; cam = set_cam(loc, tgt, lens)
    B0 = dict(body=bounds(ob0), head=bounds(oh0)); srcs = steam_for(name)
    C['plate_render_s'] = render(f'{OUT}/plate'); REG, LAY = {}, {}
    for s_ in order:
        tb = time.time(); box = None; rs = 0.0
        if s_ != BASE:
            ob, oh = BUILD[name](s_); bs = round(time.time() - tb, 1); kd, mg, ext = kind(name, s_, BASE)
            box = clip_box(union(bounds(ob if kd == 'body' else oh), B0[kd]), mg, ext)
            rs = render(f'{OUT}/st{order.index(s_):02d}', box)
        else: bs = 0.0
        REG[s_] = dict(idx=order.index(s_), box=box, build_s=bs, render_s=rs)
        bl.log(f'{name} STATE {order.index(s_)} {s_}: build {bs}s, render {rs}s, region {box} ({share(box)})')
        if name in ('s06', 's07'): srcs = steam_for(name)                    # (his mug is remade with him, or moves with her hand)
        for i, si in enumerate(STATES):
            if si == s_ and srcs: LAY[i] = steam_layer(srcs, sh['start'] + i / 15, f'{OUT}/lay{i:03d}')
    timing, costs, files = [], [], {}
    if not A['dry']:
        plate = np.load(f'{OUT}/plate.npz')['rgb'].astype(np.float32); cache = {}
        for i, s_ in enumerate(STATES):
            r_ = REG[s_]; lb, lr = LAY.get(i, (None, 0.0)); key = (s_, i if lb else None)
            if key not in files:
                comp = plate.copy()
                if r_['box']:
                    b = r_['box']; reg = cache.get(r_['idx'])
                    if reg is None: reg = cache[r_['idx']] = np.load(f"{OUT}/st{r_['idx']:02d}.npz")['rgb'].astype(np.float32)
                    w = feather(b, A['feather']); comp[b[1]:b[3], b[0]:b[2]] = reg[b[1]:b[3], b[0]:b[2]] * w + comp[b[1]:b[3], b[0]:b[2]] * (1 - w)
                if lb:
                    z = np.load(f'{OUT}/lay{i:03d}.npz'); L = z['rgb'].astype(np.float32); a = z['alpha'].astype(np.float32)[..., None]; b = lb
                    comp[b[1]:b[3], b[0]:b[2]] = L[b[1]:b[3], b[0]:b[2]] + (1 - a[b[1]:b[3], b[0]:b[2]]) * comp[b[1]:b[3], b[0]:b[2]]
                files[key] = f'p{i:03d}.png'; bl.save_png(f'{OUT}/{files[key]}', post.finish(comp))
            first = s_ not in STATES[:i]
            timing.append(dict(i=i, t=round(sh['start'] + i / 15, 4), file=files[key]))
            costs.append(dict(i=i, file=files[key], state=r_['idx'], build_s=r_['build_s'] if first else 0.0, render_s=(r_['render_s'] if first else 0.0) + lr,
                              region_share=share(r_['box']) if first else 0.0, layer_share=share(lb)))
        for f in os.listdir(OUT):
            if f.endswith('.npz') or (f.startswith(('st', 'lay', 'plate')) and f.endswith('.png')): os.remove(f'{OUT}/{f}')
    C['states'] = len(order); C['total_s'] = round(time.time() - ts, 1)
    json.dump(timing, open(f'{OUT}/timing.json', 'w'), indent=1); json.dump(dict(summary=C, pictures=costs), open(f'{OUT}/costs.json', 'w'), indent=1)
    bl.log(f'SHOT {name} ' + json.dumps(C)); COST['shots'][name] = C
    for o in list(bpy.data.objects):                                       # what this shot added that the next doesn't want
        if o.name.startswith(('kl_', 'officer_sit', 'o_')): bpy.data.objects.remove(o, do_unlink=True)
COST['total_s'] = round(time.time() - T0, 1); bl.log('COST ' + json.dumps(COST))
