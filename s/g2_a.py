# Camera A, the master (Gate 2): the approved hero still, with HQ's fixes. Behind your own chair; e, e2, faces, boards and lights change per beat.
import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, bpy, math
from mathutils import Matrix, Vector
from jl import bl, sdf as S, mats as M
from d1 import frank, frank_head as FH, frank_body as FB, judges as J, theatre as T, house as HS
A = bl.args(w=540, h=960, spp=48, name='A', detail=.7, fur=.45, e='warm', pose='oath', fstop=5.6, crop='', view='hero', bulbs=0.0, beat='open', faces='polite,hype,wow,doubt,smirk', boards='', lift=0.0, star=0)
BEAT = A['beat']; FC = A['faces'].split(',')
bl.reset()
CAM = np.array([0.0, -12.0, 2.1]); TGT = np.array([0.0, 0.0, .66]); LENS = 66.0
fwd = (TGT - CAM) / np.linalg.norm(TGT - CAM); right = np.array([1.0, 0, 0]); up = np.cross(right, fwd); FPX = 1080 * LENS / 24


def px(x, y, d):
    return CAM + fwd * d + right * ((x - 540) / FPX * d) + up * ((960 - y) / FPX * d)


m = T.build(T.materials(), CAM, foot_power=1.3)
# ------------------------------------------------------------------ the man
MX, MS = -.40, .97; MIR = np.array([1.47, 2.22, 0.0]); HZ = 1.55
man, info = FB.build(FH.expr(A['e']), pose=A['pose'], detail=A['detail'], fur=A['fur'], headrot=dict(warm=(-3, 2, 4), glance=(-3, 1, 3)).get(A['e'], (-6, 1, 5)), hs_l=.47, lift=A['lift'], mirror_at=(MIR + [0, 0, HZ] - np.array([MX, 0, 0])) / MS)
man.location = (MX, 0, 0); man.scale = (MS,) * 3
bpy.context.view_layer.update()
hand = np.array(man.matrix_world @ (info['hand_l'] @ Vector((0, .42, 0))))
T.cheval(m, MIR, CAM, np.array([MX - .09, .12, 0]), w=1.06, z0=.18, z1=3.22, power=A['bulbs'], bulb_gap=.32, bevel=.045, spots=True)
T.easel(m, (-1.185, -.80, -.075), ['FRANK LEE', 'NEVER', 'TOLD A LIE'], .95, .80, 8, size=.228, ink='#3a0806', card='#a58f66')
# ------------------------------------------------------------------ five chairs in a row; four machines have turned round in theirs
jm = J.mats(); ST = 1.30; VW = A['view']; Y0 = 180 if VW in ('stage', 'panel') else 0; FL = 180 - Y0      # from behind: bodies face the stage, heads have swung right round to us
ROW = [('CLAUSE', 112, 1258, 6.25, .56, '#5b4a2c', '#2a1d12', '#e9d9b4'), ('CHATTY', 298, 1240, 6.60, .58, '#2c5f57', '#14302c', '#bff0da'), ('GEM & MINI', 654, 1252, 6.60, .58, '#39396f', '#1c1b40', '#f0eeff'), ('GROCK', 850, 1238, 6.25, .62, '#4f1b18', '#140d0b', '#ff6a50')]
PLC = {}; ZF = -.86
for i, (nm, x, y, d, sc, paint, board, ink) in enumerate(ROW):
    p = px(x, y, d); PLC[nm] = p; b = px(x, 1508, d - .20); cs = .585; c_ = T.name_chair(m, nm, paint, board, ink, seed=i + 3, w=.64, foot=(ZF - (float(b[2]) - .545 * cs)) / cs, textw=.86 if i != 2 else .92); c_.scale = (cs,) * 3
    c_.location = (float(b[0]), float(b[1]) + .275 * cs, float(b[2]) - .545 * cs); c_.rotation_euler = (0, 0, math.radians((-6, 3, -3, 6)[i]))


def put(root, p, sc, yaw, pitch=0, roll=0):
    root.location = [float(a) for a in p]; root.scale = (sc,) * 3; root.rotation_euler = (math.radians(pitch), math.radians(roll), math.radians(yaw + Y0))


r, h = J.clause(jm, FC[0], .12, strength=ST, tick=VW != 'hero'); put(r, PLC['CLAUSE'], .56, 14 + FL); h.rotation_euler = (math.radians(3), math.radians(-5), math.radians(-14 - FL + 22))
r, h = J.chatty(jm, FC[1], .12, strength=ST, tail=1); BT = 112 if FL else 10; put(r, PLC['CHATTY'], .56, BT, 0, 0); h.rotation_euler = (math.radians(4), math.radians(8), math.radians(14 - BT))      # sideways on the chair, looking over a shoulder
r, (hg, hm) = J.gemmini(jm, FC[2], FC[3], .12, strength=ST); put(r, PLC['GEM & MINI'], .60, -6); hg.rotation_euler = (math.radians(4), math.radians(8), math.radians(6 - 8)); hm.rotation_euler = (math.radians(0), math.radians(-6), math.radians(6 + 34)); hm.scale = (1.18,) * 3; hm.location = (-.262, -.02, -.005)
r, h = J.grock(jm, FC[4], .10, strength=ST * .82, back='', crack=VW != 'hero'); BT = -118 if FL else -10; put(r, PLC['GROCK'], .53, BT, 0, 0); h.scale = (1.17,) * 3; h.location = (0, 0, .03); h.rotation_euler = (math.radians(2), math.radians(-6), math.radians(-12 - BT))
# ------------------------------------------------------------------ your chair, empty, its sign at head height
sc = .62; p = px(476, 1345, 5.9); c = T.chair(m, power=9, sign='both' if VW in ('stage', 'panel') else True, sign_at=.80, sign_w=.70, tall=1.18, foot=(ZF - (float(p[2]) - .80 * sc)) / sc)
c.scale = (sc,) * 3; c.location = [float(a) for a in (p - np.array([0, -.285, .80]) * sc)]; c.rotation_euler = (0, 0, math.radians(-3))
cu = bl.sculpt('cushion', S.union(S.box((0, 0, .15), (.265, .235, .085), .075), S.ellip((0, 0, .15), (.285, .25, .135)), k=.06), (-.4, -.4, -.05), (.4, .4, .4), .010, M.velvet('cushion', S.srgb('#6a1210'), S.srgb('#d4432c'), 6), disp=lambda P, N: S.fbm(P * 5, 2, 4) * .012 - .030 * np.exp(-((P[:, 0] ** 2 + (P[:, 2] - .16) ** 2) / .004)) * (P[:, 1] < 0)); cu.parent = c
# the desk beyond them
dk = px(480, 1420, 8.3); rl_ = HS.ruler(dk[1], dk[2], x0=-2.5, x1=2.5, depth=.50, thick=.09, name='desk')
bl.bevel_box('deskfront', (5.0, .06, .9), m['apron'], .02, 3, loc=(0, dk[1] + .2, dk[2] - .5))
bl.bevel_box('tabletop', (16, 9, .2), M.plain('baize', S.srgb('#0b2620'), .95, spec=.1), .02, 2, loc=(0, -6.5, ZF - .10))
# ------------------------------------------------------------------ light: one follow spot, the footlights, two rims; the near half falls to dark
bl.world((.030, .030, .045), .42)
bl.light('SPOT', (-1.6, -9.8, 6.2), (MX + .12, 0, 1.72), 6300, bl.kelvin(4300), .16, spot=23.5, blend=.22, name='follow')
bl.light('SPOT', (-.2, -.9, 5.6), (-.1, 2.75, 1.5), 420, (1, .50, .42), .5, spot=58, blend=1.0, name='glow_curtain')
bl.light('AREA', (-3.0, -4.6, 2.6), (-.4, 0, 1.8), 85, bl.kelvin(4200), 1.2, name='side_fill')
bl.light('AREA', (1.9, 2.0, 4.4), (-.2, 0, 2.0), 235, bl.kelvin(5400), 1.0, name='rim_cool')
bl.light('AREA', (-2.4, 2.0, 2.9), (-.2, 0, 1.6), 150, (1, .36, .22), .9, name='rim_red')
bl.light('SPOT', (.15, 2.35, 3.5), tuple(hand), 300, bl.kelvin(4600), .20, spot=46, blend=.8, name='handlight')
bl.light('AREA', (-1.2, -9.0, 4.4), (0, -5.6, .5), 185, bl.kelvin(5600), 2.0, name='judge_top').visible_glossy = False
bl.light('AREA', (0, -7.6, 1.6), (0, -6.4, -.8), 14, bl.kelvin(5200), 3.0, size_y=1.0, name='mat_glow')
bl.light('AREA', (1.6, -10.4, 1.9), (0, -5.6, .5), 66, bl.kelvin(6400), 1.8, name='judge_front')
bl.light('SPOT', (-1.9, -4.6, 3.2), (-1.18, -.8, .75), 16, bl.kelvin(4200), .25, spot=22, blend=.9, name='side_sign')
for sx in (-1, 1): bl.light('AREA', (sx * 2.4, -3.6, 2.2), (sx * .6, -5.8, .4), 70, bl.kelvin(3200), .8, name='judge_rim')
for (x, y, d, col, pw) in ((108, 1258, 5.95, '#ffd9a0', 1.5), (298, 1240, 6.3, '#63ffb9', 1.4), (846, 1240, 5.95, '#ff5140', 1.9), (690, 1170, 6.3, '#5db4ff', 1.2)):
    l = bl.light('POINT', tuple(px(x, y, d)), None, pw, S.srgb(col), .12, name='glow'); l.visible_glossy = False
if BEAT == 'vote':
    for o in bpy.data.objects:
        if o.type == 'LIGHT' and o.name.startswith(('judge', 'glow', 'mat_glow')): o.data.energy *= .22
    q_ = px(476, 1500, 5.9); bl.light('SPOT', tuple(q_ + np.array([0, -.2, 3.4])), tuple(q_), 300, bl.kelvin(4300), .10, spot=15, blend=.5, name='chairspot'); HS.beam(tuple(q_ + np.array([.10, 0, 3.0])), tuple(q_ + np.array([0, 0, -.9])), .03, .34, .05, power=2.6)
if A['boards']:
    for k_, (tx_, x_, col_, ink_) in enumerate(zip(A['boards'].split(','), (-1.14, 1.16), ('#1f4a3c', '#5a1a18'), ('#e9f2d6', '#f6dcc4'))):
        fb_ = HS.fly_board(m, tx_.replace('_', ' '), w=1.02 if k_ == 0 else .98, h=.40, size=.26, up=3.4, board=col_, ink=ink_, seed=k_ + 1); fb_.location = (x_, -.10 if k_ == 0 else 1.2, 3.34 if k_ == 0 else 3.62); fb_.rotation_euler = (0, math.radians((2, -2.4)[k_]), math.radians((-3, 4)[k_]))
bl.unlink_light([o for o in bpy.data.objects if o.name.startswith(('rim_', 'handlight', 'side_fill'))], [o for o in bpy.data.objects if o.name.startswith(('back', 'wing', 'cglass'))])
bl.unlink_light([o for o in bpy.data.objects if o.name.startswith(('judge', 'follow', 'mat_glow', 'glow', 'L'))and o.type == 'LIGHT'], [o for o in bpy.data.objects if o.name.startswith('cglass')])
for o in bpy.data.objects:
    if o.name.startswith(('thread', 'reel', 'spool', 'flange', 'sp_')): o.visible_glossy = False
bpy.context.view_layer.update()
for o in bpy.data.objects:                                              # his raised arm stays out of the mirror: one hand in there, not two
    if o.name.startswith(('hand_r', 'sleeve_r', 'nail', 'cuff', 'patch', 'fzsr', 'fzr')) and o.type in ('MESH', 'CURVES', 'CURVE'):
        bx = [o.matrix_world @ Vector(c_) for c_ in o.bound_box]
        if sum(v_.x for v_ in bx) / 8 < MX - .45 and sum(v_.y for v_ in bx) / 8 > -2: o.visible_glossy = False
cam = bl.camera(tuple(CAM), tuple(TGT), LENS, fstop=A['fstop'], focus=float(10.2))
for nm, p in (('man top', (MX, 0, 3.4 * MS)), ('man feet', (MX, 0, 0)), ('oath hand', (MX - 1.1, -.3, 2.7)), ('hand', tuple(hand)), ('mirror', tuple(MIR + [0, 0, 1.6]))):
    bl.log('AT', nm, [round(v) for v in bl.project(cam, p, 1080, 1920)])
if VW != 'hero':
    if VW in ('stage', 'panel'):
        for o in bpy.data.objects:
            if o.name.startswith(('back', 'swag', 'braid', 'fringe', 'cglass', 'cframe', 'cback', 'cb', 'cfoot', 'cpost')): o.visible_camera = False
        bl.light('AREA', (.6, -2.2, 2.2), (0, -5.6, .4), 130, bl.kelvin(3900), 2.0, name='stage_to_judges'); bl.light('AREA', (1.6, 2.4, 2.6), (MX, 0, 1.7), 60, bl.kelvin(5200), .8, name='back_key')
        rng = np.random.default_rng(8)
        for i in range(26):
            q = (rng.uniform(-5, 5), rng.uniform(-21, -15), rng.uniform(-.5, 5.5)); o = bl.sculpt('bk', S.sphere((0, 0, 0), .07), (-.1,) * 3, (.1,) * 3, .02, M.emit('bk%d' % i, (1, rng.uniform(.5, .8), rng.uniform(.2, .5)), rng.uniform(4, 12))); o.location = q
        cam.location = (.52, 4.0, 2.55); tg = Vector((.42, -5.4, .62)); cam.data.lens = 38; cam.data.dof.focus_distance = 5.0; cam.data.dof.aperture_fstop = 2.4
    if VW == 'panel':
        cam.location = (-.10, -1.9, 1.50); tg = Vector((-.10, -5.8, .52)); cam.data.lens = 41; cam.data.dof.focus_distance = 4.0; cam.data.dof.aperture_fstop = 2.8
    if VW == 'row':
        cam.location = (-2.35, -9.4, 1.30); tg = Vector((.95, -2.6, .98)); cam.data.lens = 46; cam.data.dof.focus_distance = 5.0; cam.data.dof.aperture_fstop = 2.2
    cam.rotation_euler = (tg - cam.location).to_track_quat('-Z', 'Y').to_euler()
if A['view'] == 'hero': bl.safe_check(cam, prefixes=('clause_face', 'chatty_face', 'grock_face', 'gem_face', 'mini_face', 'clause2_face', 'chatty2_face', 'grock2_face', 'gem2_face', 'mini2_face', 'clause_tv', 'chatty_tv', 'grock_tv', 'gem_tv', 'mini_tv', 'ledboard', 'you', 's_skull', 't_head', 'head', 'hand_r', 's_hair', 't_hair', 'wave'))
bd = tuple(float(v) for v in A['crop'].split(',')) if A['crop'] else None
HS.dust(CAM, 40, axis=((-1.2, -7, 4.6), (MX, 0, 1.8)), width=1.1, power=.22, r=(.003, .007))
bl.render(f"out/{A['name']}", A['w'], A['h'], A['spp'], border=bd, look=dict(vignette=.30, lift=(.004, .004, .006)))
