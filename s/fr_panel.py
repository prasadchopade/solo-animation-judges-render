# THE FRIDAY ROBBER, P4: the judges' panel (Gate 2's row, from behind your chair, closer and lower; the stage empty and dim behind).
#   mode=plate   shot 8's plate (Gate 2's plate trick): the panel with dark screens (<name>_off), each screen's light alone
#                (<name>_glow_<screen>, at gw x gh, scaled up later) and its mask (<name>_mask_<screen>), and where each screen lands
#                (<name>.json): the typing dots, the pop and GUILTY are drawn on in 2D, no renders.
#   mode=swivel  segment C: the four judges swivel their screens from your empty chair to the lens, eased, faces lit. Pose s is
#                rendered whole for s=0 and only inside the band of the heads for the others (the rest doesn't move).
#                poses = a comma list of swivel amounts (0 = looking at your chair, 1 = at the lens).
# out/<name>_log.json: the seconds of each picture, the band, where the heads and name plates land.
import sys, os, json, time, math; sys.path.insert(0, os.getcwd())
import numpy as np, bpy
from mathutils import Vector
from jl import bl, sdf as S, mats as M
from d1 import judges as J, theatre as T, house as HS
A = bl.args(mode='plate', w=1080, h=1920, spp=48, gw=540, gh=960, gspp=24, name='P', poses='0,1', turn=75.0, hscale=1.10, stage=.45, fstop=4.0, mspp=48,
            view='3q', cx=-2.15, cy=-6.93, cz=2.40, tx=-.10, ty=-5.75, tz=.30, lens=41.0, pitch=-14.0)
R = math.radians; W, H = A['w'], A['h']; LOG = dict(args=A, pictures={}); T0 = time.time()
GRADE = dict(vignette=.26, lift=(.010, .011, .015), threshold=1.35, glow=.085, slope=1.06, power=1.10, sat=1.10, grain=.0085)   # finish2's
bl.reset(); bpy.context.scene.render.use_persistent_data = True
CAM = np.array([0.0, -12.0, 2.1]); TGT = np.array([0.0, 0.0, .66]); LENS = 66.0                  # Gate 2's camera A: the row is laid out by it
fwd = (TGT - CAM) / np.linalg.norm(TGT - CAM); right = np.array([1.0, 0, 0]); up = np.cross(right, fwd); FPX = 1080 * LENS / 24
PCAM = dict(loc=tuple(CAM + fwd * .8), tgt=tuple(TGT + np.array([.02, 0, -.40])), lens=58.0)       # view=a: the panel from behind your chair
if A['view'] == '3q': PCAM = dict(loc=(A['cx'], A['cy'], A['cz']), tgt=(A['tx'], A['ty'], A['tz']), lens=A['lens'])   # along the row from above CLAUSE's end: the four overlap in depth


def px(x, y, d):
    return CAM + fwd * d + right * ((x - 540) / FPX * d) + up * ((960 - y) / FPX * d)


def save():
    json.dump(LOG, open(f"out/{A['name']}_log.json", 'w'), indent=1)


m = T.build(T.materials(), tuple(CAM), foot_power=1.3, boards='calm', apron='plain')
jm = J.mats(); ST = 1.30; ZF = -.86
ROW = [('CLAUSE', 112, 1258, 6.25, '#5b4a2c', '#2a1d12', '#f2e4c2'), ('CHATTY', 298, 1240, 6.60, '#2c5f57', '#14302c', '#d2fbe8'), ('GEM & MINI', 654, 1252, 6.60, '#39396f', '#1c1b40', '#f6f4ff'), ('GROCK', 850, 1238, 6.25, '#4f1b18', '#140d0b', '#ffb39c')]
PLC = {}
for i, (nm, x, y, d, paint, board, ink) in enumerate(ROW):                      # the name plates: Gate 2's, the inks brighter (GROCK's G must read)
    p = px(x, y, d); PLC[nm] = p; b = px(x, 1508, d - .20); cs = .585; c_ = T.name_chair(m, nm, paint, board, ink, seed=i + 3, w=.64, foot=(ZF - (float(b[2]) - .545 * cs)) / cs, textw=.86 if i != 2 else .92); c_.scale = (cs,) * 3
    c_.location = (float(b[0]), float(b[1]) + .275 * cs, float(b[2]) - .545 * cs); c_.rotation_euler = (0, 0, R((-6, 3, -3, 6)[i]))


def put(root, p, sc, yaw):
    root.location = [float(a) for a in p]; root.scale = (sc,) * 3; root.rotation_euler = (0, 0, R(yaw))


# the four, as Gate 2's hero (bodies to the stage, heads swung round to us); HEADS: (head, its rotation at the lens, which way it turns to your chair)
HEADS = []
r, h = J.clause(jm, 'polite', .12, strength=ST, tick=False); put(r, PLC['CLAUSE'], .56, 194); h.rotation_euler = (R(3), R(-5), R(-14 - 180 + 22)); HEADS.append((h, 1))
r, h = J.chatty(jm, 'hype', .12, strength=ST, tail=1); put(r, PLC['CHATTY'], .56, 112); h.rotation_euler = (R(4), R(8), R(14 - 112)); HEADS.append((h, 1))
r, (hg, hm) = J.gemmini(jm, 'wow', 'doubt', .12, strength=ST); put(r, PLC['GEM & MINI'], .60, -6); hg.rotation_euler = (R(4), R(8), R(-2)); hm.rotation_euler = (0, R(-6), R(40)); hm.scale = (1.18,) * 3; hm.location = (-.262, -.02, -.005)
HEADS += [(hg, -1), (hm, -1)]
r, h = J.grock(jm, 'smirk', .10, strength=ST * .82, back='', crack=False); put(r, PLC['GROCK'], .53, -118); h.scale = (1.17,) * 3; h.location = (0, 0, .03); h.rotation_euler = (R(2), R(-6), R(-12 + 118)); HEADS.append((h, -1))
bpy.context.view_layer.update()


def face_lens(o, pitch=0.0):
    """Turn o about its own up so its front (-Y) points at the lens, and tip it back by pitch degrees."""
    bpy.context.view_layer.update(); f = np.array(o.matrix_world.to_3x3() @ Vector((0, -1, 0)))[:2]; d = (np.array(PCAM['loc']) - np.array(o.matrix_world.translation))[:2]
    a = math.atan2(f[0] * d[1] - f[1] * d[0], f @ d); e = list(o.rotation_euler); e[2] += a; e[0] += R(pitch); o.rotation_euler = e


if A['view'] == '3q':
    for h, _ in HEADS: face_lens(h, A['pitch'])
    for o in [o for o in bpy.data.objects if o.type == 'EMPTY' and o.name.startswith('nb')]: face_lens(o)                        # the name boards turned to us
END = [tuple(h.rotation_euler) for h, _ in HEADS]
for h, _ in HEADS: h.scale = tuple(v * A['hscale'] for v in h.scale)                 # the screens a touch bigger: the panel reads first
# your chair, empty, its sign lit
sc = .62; p = px(476, 1345, 5.9); c = T.chair(m, power=9, sign=True, sign_at=.80, sign_w=.70, tall=1.18, foot=(ZF - (float(p[2]) - .80 * sc)) / sc)
c.scale = (sc,) * 3; c.location = [float(a) for a in (p - np.array([0, -.285, .80]) * sc)]; c.rotation_euler = (0, 0, R(-3))
cu = bl.sculpt('cushion', S.union(S.box((0, 0, .15), (.265, .235, .085), .075), S.ellip((0, 0, .15), (.285, .25, .135)), k=.06), (-.4, -.4, -.05), (.4, .4, .4), .010, M.velvet('cushion', S.srgb('#6a1210'), S.srgb('#d4432c'), 6), disp=lambda P, N: S.fbm(P * 5, 2, 4) * .012 - .030 * np.exp(-((P[:, 0] ** 2 + (P[:, 2] - .16) ** 2) / .004)) * (P[:, 1] < 0)); cu.parent = c
dk = px(480, 1420, 8.3); HS.ruler(dk[1], dk[2], x0=-2.5, x1=2.5, depth=.50, thick=.09, name='desk')
bl.bevel_box('deskfront', (5.0, .06, .9), m['apron'], .02, 3, loc=(0, dk[1] + .2, dk[2] - .5))
bl.bevel_box('tabletop', (16, 9, .2), M.plain('baize', S.srgb('#0b2620'), .95, spec=.1), .02, 2, loc=(0, -6.5, ZF - .10))
# light: Gate 2's master, the empty stage behind turned down (less behind the panel), a soft light on the name plates
k = A['stage']; bl.world((.030, .030, .045), .42)
bl.light('SPOT', (-1.6, -9.8, 6.2), (-.28, 0, 1.72), 6300 * k, bl.kelvin(4300), .16, spot=23.5, blend=.22, name='follow')
bl.light('SPOT', (-.2, -.9, 5.6), (-.1, 2.75, 1.5), 420 * k, (1, .50, .42), .5, spot=58, blend=1.0, name='glow_curtain')
bl.light('AREA', (-3.0, -4.6, 2.6), (-.4, 0, 1.8), 85 * k, bl.kelvin(4200), 1.2, name='side_fill')
bl.light('AREA', (1.9, 2.0, 4.4), (-.2, 0, 2.0), 200 * k, bl.kelvin(4600), 1.0, name='rim_cool')
bl.light('AREA', (-2.4, 2.0, 2.9), (-.2, 0, 1.6), 150 * k, (1, .36, .22), .9, name='rim_red')
bl.light('AREA', (-1.2, -9.0, 4.4), (0, -5.6, .5), 185, bl.kelvin(5600), 2.0, name='judge_top').visible_glossy = False
bl.light('AREA', (0, -7.6, 1.6), (0, -6.4, -.8), 14, bl.kelvin(5200), 3.0, size_y=1.0, name='mat_glow')
bl.light('AREA', (1.6, -10.4, 1.9), (0, -5.6, .5), 66, bl.kelvin(6400), 1.8, name='judge_front')
bl.light('AREA', (0, -9.2, .25), (0, -6.0, .22), 55, bl.kelvin(4400), 2.6, size_y=.4, name='plate_key').visible_glossy = False
for sx in (-1, 1): bl.light('AREA', (sx * 2.4, -3.6, 2.2), (sx * .6, -5.8, .4), 70, bl.kelvin(3200), .8, name='judge_rim')
for (x, y, d, col, pw) in ((108, 1258, 5.95, '#ffd9a0', 1.5), (298, 1240, 6.3, '#63ffb9', 1.4), (846, 1240, 5.95, '#ff5140', 1.9), (690, 1170, 6.3, '#5db4ff', 1.2)):
    l = bl.light('POINT', tuple(px(x, y, d)), None, pw, S.srgb(col), .12, name='glow'); l.visible_glossy = False
bl.unlink_light([o for o in bpy.data.objects if o.name.startswith(('rim_', 'side_fill'))], [o for o in bpy.data.objects if o.name.startswith(('back', 'wing'))])
for o in bpy.data.objects:
    if o.name.startswith(('thread', 'reel', 'spool', 'flange', 'sp_')): o.visible_glossy = False
cam = bl.camera(PCAM['loc'], PCAM['tgt'], PCAM['lens'], fstop=A['fstop'], focus=float(np.linalg.norm(np.array(PLC['CHATTY']) * .5 + np.array(PLC['GEM & MINI']) * .5 - np.array(PCAM['loc']))))
LOG['camera'] = PCAM; LOG['build_s'] = round(time.time() - T0, 1); bpy.context.view_layer.update()


def pose(s):
    """s = 0: each head turned to your chair; 1: Gate 2's hero, to the lens."""
    for (h, side), e in zip(HEADS, END): h.rotation_euler = (e[0], e[1], e[2] + side * R(A['turn']) * (1 - s))
    bpy.context.view_layer.update()


def boxes(prefixes):
    out = {}
    for o in bpy.data.objects:
        if o.type == 'MESH' and o.name.startswith(prefixes):
            P = np.array([bl.project(cam, tuple(o.matrix_world @ Vector(c_)), W, H) for c_ in o.bound_box]); out.setdefault(o.name.split('.')[0], []).append(P)
    return {k: [round(float(v)) for v in (np.vstack(v)[:, 0].min(), np.vstack(v)[:, 1].min(), np.vstack(v)[:, 0].max(), np.vstack(v)[:, 1].max())] for k, v in out.items()}


SCR = ('clause_face', 'chatty_face', 'grock_face', 'gem_face', 'mini_face')


def screens(): return [o for o in bpy.data.objects if o.name.startswith(SCR)]


def shot(name, w=W, h=H, spp=None, **kw):
    t0 = time.time(); _, dt = bl.render(f"out/{A['name']}_{name}", w, h, spp or A['spp'], look=GRADE, **kw)
    LOG['pictures'][name] = dict(render_s=round(dt, 1), wall_s=round(time.time() - t0, 1)); save()


if A['mode'] == 'plate':
    pose(1.0); LOG['where'] = dict(screens=boxes(SCR), plates=boxes(('nboard',)))
    out = {}
    for o in screens():                                                         # each screen's four corners in the picture (Gate 2's corners)
        b = [Vector(c_) for c_ in o.bound_box]; x0, x1 = min(v.x for v in b), max(v.x for v in b); z0, z1 = min(v.z for v in b), max(v.z for v in b); y = max(v.y for v in b)
        out[o.name] = [bl.project(cam, o.matrix_world @ Vector(q), W, H) for q in ((x0, y, z1), (x1, y, z1), (x1, y, z0), (x0, y, z0))]
    json.dump(dict(screens=out, w=W, h=H), open(f"out/{A['name']}.json", 'w'))
    for o in screens():
        for mt in o.data.materials:
            p_ = next(n for n in mt.node_tree.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled'); p_.inputs['Emission Strength'].default_value = 0.0
    shot('off')
    for o in bpy.data.objects:
        if o.type == 'LIGHT': o.hide_render = True
    bl.world((0, 0, 0), 0)
    for mt in bpy.data.materials:                                               # nothing else glows in the light passes
        if mt.node_tree and not mt.name.startswith('m_'):
            for n in mt.node_tree.nodes:
                if n.bl_idname == 'ShaderNodeEmission':
                    for l_ in list(n.inputs[1].links): mt.node_tree.links.remove(l_)
                    n.inputs[1].default_value = 0
    for f in SCR:
        for o in screens():
            for mt in o.data.materials:
                p_ = next(n for n in mt.node_tree.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled'); s_ = p_.inputs['Emission Color']
                for l_ in list(s_.links): mt.node_tree.links.remove(l_)
                s_.default_value = (1, 1, 1, 1); p_.inputs['Emission Strength'].default_value = 1.0 if o.name.startswith(f) else 0.0
        shot(f'glow_{f}', A['gw'], A['gh'], A['gspp'])
        shot(f'mask_{f}', spp=A['mspp'], bounces=(0, 0, 0, 0), denoise=False, noise=.002)
else:
    P_ = [float(v) for v in A['poses'].split(',')]

    def fam(o): return [o] + [q for c_ in o.children for q in fam(c_)]

    def proj(P):
        sc_ = bpy.context.scene; sc_.render.resolution_x, sc_.render.resolution_y = W, H; dg = bpy.context.evaluated_depsgraph_get()
        M_ = np.array(cam.calc_matrix_camera(dg, x=W, y=H)) @ np.array(cam.matrix_world.inverted()); X = np.c_[P, np.ones(len(P))] @ M_.T; n_ = X[:, :3] / X[:, 3:4]
        return np.stack([(n_[:, 0] + 1) / 2 * W, (1 - n_[:, 1]) / 2 * H], 1)
    allb = []
    for s in P_:                                                                # the band: every head in every pose, wigs and screens and all
        pose(s)
        for h, _ in HEADS:
            for o in fam(h):
                if o.type == 'MESH': allb.append(proj(np.array([tuple(o.matrix_world @ Vector(c_)) for c_ in o.bound_box])))
    pose(P_[0]); LOG['where'] = dict(plates=boxes(('nboard',)))
    allb = np.vstack(allb); y0 = max(0, int(allb[:, 1].min()) - 40); y1 = min(H, int(allb[:, 1].max()) + 60)
    LOG['band_px'] = [0, y0, W, y1]; save()
    for i, s in enumerate(P_):
        pose(s); shot(f'pose{i:02d}', border=None if i == 0 else (0.0, 1.0, 1 - y1 / H, 1 - y0 / H)); LOG['pictures'][f'pose{i:02d}']['s'] = s
LOG['total_s'] = round(time.time() - T0, 1); save(); bl.log('DONE', LOG['total_s'])
