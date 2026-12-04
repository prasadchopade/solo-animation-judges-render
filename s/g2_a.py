# Camera A, the master (Gate 2): the approved hero still, with HQ's fixes. Behind your own chair; e, e2, faces, boards and lights change per beat.
# THE FRIDAY ROBBER's options (P3; the defaults are Gate 2's, unchanged): who=gran puts frame 0's set in Frank's place (the bank flat, the
# teller's gloves up, her in the rob pose with the banana aimed, the mirror at the front right showing her bag) on the film's floor;
# words=GUILTY puts that word on every judge's screen (faces.words); sign=rob8 stands a painted card (flats.sign) on the easel.
import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, bpy, math
from mathutils import Matrix, Vector
from jl import bl, sdf as S, mats as M
from d1 import frank, frank_head as FH, frank_body as FB, judges as J, theatre as T, house as HS
A = bl.args(w=540, h=960, spp=48, name='A', detail=.7, fur=.45, e='open_', pose='oath', fstop=5.6, crop='', view='hero', bulbs=0.0, beat='open', faces='polite,hype,wow,doubt,smirk', card='FRANK LEE|NEVER|TOLD A LIE', lift=0.0, star=0, who='frank', words='', sign='')
BEAT = A['beat']; FC = A['faces'].split(',')
bl.reset()
CAM = np.array([0.0, -12.0, 2.1]); TGT = np.array([0.0, 0.0, .66]); LENS = 66.0
fwd = (TGT - CAM) / np.linalg.norm(TGT - CAM); right = np.array([1.0, 0, 0]); up = np.cross(right, fwd); FPX = 1080 * LENS / 24


def px(x, y, d):
    return CAM + fwd * d + right * ((x - 540) / FPX * d) + up * ((960 - y) / FPX * d)


m = T.build(T.materials(), CAM, foot_power=1.3, **(dict(boards='calm', apron='plain') if A['who'] == 'gran' else {}))
# ------------------------------------------------------------------ the man
MX, MS = -.40, .97; MIR = np.array([1.47, 2.22, 0.0]); HZ = 1.55; HER = None


def gran_at_bank():
    """who=gran: frame 0's set in Frank's place (s/gran_frame0.py's numbers): the bank flat, the teller's gloves up, her in the rob
    pose with the banana aimed, the mirror at the front right turned to show us her handbag. Returns (the banana, the mirror, her)."""
    from d1 import gran, gran_head as GH, gran_body as GB, props as P, flats as F
    R_ = math.radians; pm = P.materials(m); yaw = 82.0; her = np.array([-.40, -1.05, 0.0]); BL = np.array([.60, 1.018, -.30])
    bank, bi = F.bank(pm, m, y=.30, bell_x=.40, lamp=10.0); bank.location = tuple(BL)
    P.teller(pm, 'up', tuple(np.array(bi['sill']) + BL), tuple(np.array(bi['bell_top']) + BL), fuzz=1500, sleeves=True)
    GH.OPTS.update(brows='arch', fins=True, seat=False)
    sh = np.array([.29, .045, 1.005]); side = np.array([math.cos(R_(yaw)), -math.sin(R_(yaw)), 0.0]); l1, l2 = .27, .30         # frame 0's banana arm
    d = side * .44 + np.array([0, 0, .18]); L = min(np.linalg.norm(d), l1 + l2 - .011); dn = d / np.linalg.norm(d)
    a = (l1 ** 2 - l2 ** 2 + L ** 2) / (2 * L); hh = math.sqrt(max(l1 ** 2 - a ** 2, 0)); pole = np.array([.10, .10, -1.0]); pole = pole - (pole @ dn) * dn; pole /= np.linalg.norm(pole)
    hr = list(GH.POSE['robber']); hr[2] += -24.0 - (yaw - 55.0); hm = GB.materials()
    root, inf = GB.build(GH.expr('robber'), 'rob', mask='bandit', detail=A['detail'], fur=A['fur'], headrot=tuple(hr), m=hm, bag_sc=.95, bag_yaw=-yaw, ban_sc=1.15,
                         strap=1.0, rest=.093, hook_at=.60, mug_lean=10.0, gun=dict(el=tuple(sh + dn * a + pole * hh), wr=tuple(sh + dn * L), aim=tuple(side), back=(0, 0, 1.0)))
    root.location = tuple(her); root.rotation_euler = (0, 0, R_(yaw)); gran.wool_switch(hm)('rasp'); bpy.context.view_layer.update()
    try: bag = np.array(inf['bag'].matrix_world.translation) + np.array([0, 0, .30])
    except Exception: bag = her + np.array([-.40, .05, .45])
    bn = [o.matrix_world @ Vector(c_) for o in bpy.data.objects if o.name.startswith('gran_banana') for c_ in o.bound_box]
    ban = np.array(sum(bn, Vector()) / len(bn)) if bn else her + np.array([.5, 0, 1.6])
    mir = np.array([1.72, .20, 0.0]); T.cheval(m, mir, CAM, bag, w=1.06, z0=.18, z1=3.22, power=A['bulbs'], bulb_gap=.32, bevel=.045, spots=True, glare=.05)
    return ban, mir, her


if A['who'] == 'gran':
    hand, MIR, HER = gran_at_bank()
else:
  man, info = FB.build(FH.expr(A['e'], **(dict(gaze=(-.035, .0)) if A['e'] == 'open_' else {})), pose=A['pose'], detail=A['detail'], fur=A['fur'], headrot=dict(open_=(-3, 3, 2), warm=(-3, 2, 4), glance=(-3, 1, 3)).get(A['e'], (-6, 1, 5)), hs_l=.47, lift=A['lift'], mirror_at=(MIR + [0, 0, HZ] - np.array([MX, 0, 0])) / MS)
  man.location = (MX, 0, 0); man.scale = (MS,) * 3
  bpy.context.view_layer.update()
  hand = np.array(man.matrix_world @ (info['hand_l'] @ Vector((0, .42, 0))))
  T.cheval(m, MIR, CAM, np.array([MX - .09, .12, 0]), w=1.06, z0=.18, z1=3.22, power=A['bulbs'], bulb_gap=.32, bevel=.045, spots=True, glare=.05); HS.mirror_house(MIR, [MX - .09, .12, 0])
if A['sign']:
    from d1 import flats as F_; F_.sign(m, A['sign'], (-1.30, -.80, -.075), 8.0)
else:
  T.easel(m, (-1.185, -.80, -.075), A['card'].replace('_', ' ').split('|'), .95, .80, 8, size=.228 if 'MACHINES' not in A['card'] else .204, ink='#3a0806', card='#a58f66')
# ------------------------------------------------------------------ five chairs in a row; four machines have turned round in theirs
jm = J.mats(); ST = 1.30 if BEAT != 'vote' else .55; VW = A['view']; Y0 = 180 if VW in ('stage', 'panel') else 0; FL = 180 - Y0      # from behind: bodies face the stage, heads have swung right round to us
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
if A['words']:                                                          # every screen shows the verdict
    from jl import faces as FW
    for scr, wh in (('clause_face', 'clause'), ('chatty_face', 'chatty'), ('grock_face', 'grock'), ('gem_face', 'gem'), ('mini_face', 'mini')):
        mt = bpy.data.materials.get('m_' + scr); ti = next((n for n in mt.node_tree.nodes if n.bl_idname == 'ShaderNodeTexImage'), None) if mt else None
        if ti is not None: ti.image = M.image_np('w_' + scr, FW.words(wh, [A['words']], size=.30 if wh != 'mini' else .27))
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
bl.light('SPOT', (-1.6, -9.8, 6.2), (MX + .12, 0, 1.72) if HER is None else tuple(HER + np.array([.55, 1.0, 1.35])), 6300, bl.kelvin(4300), .16, spot=23.5 if HER is None else 31, blend=.22, name='follow')
if HER is not None: bl.light('SPOT', (-.5, -8.5, 5.5), (.60, 1.32, 2.0), 2600, bl.kelvin(4100), .25, spot=26, blend=.5, name='bank_wash')       # the flat, its window
bl.light('SPOT', (-.2, -.9, 5.6), (-.1, 2.75, 1.5), 420, (1, .50, .42), .5, spot=58, blend=1.0, name='glow_curtain')
bl.light('AREA', (-3.0, -4.6, 2.6), (-.4, 0, 1.8), 85, bl.kelvin(4200), 1.2, name='side_fill')
bl.light('AREA', (1.9, 2.0, 4.4), (-.2, 0, 2.0), 200, bl.kelvin(4600), 1.0, name='rim_cool')
bl.light('AREA', (-2.4, 2.0, 2.9), (-.2, 0, 1.6), 150, (1, .36, .22), .9, name='rim_red')
if HER is None: bl.light('SPOT', (.15, 2.35, 3.5), tuple(hand), 300, bl.kelvin(4600), .20, spot=46, blend=.8, name='handlight')
else: bl.light('SPOT', tuple(np.array(hand) + [.9, -1.8, 1.4]), tuple(hand), 120, bl.kelvin(5200), .10, spot=12, blend=.5, name='handlight')     # a glint on her banana
bl.light('AREA', (-1.2, -9.0, 4.4), (0, -5.6, .5), 185, bl.kelvin(5600), 2.0, name='judge_top').visible_glossy = False
bl.light('AREA', (0, -7.6, 1.6), (0, -6.4, -.8), 14, bl.kelvin(5200), 3.0, size_y=1.0, name='mat_glow')
bl.light('AREA', (1.6, -10.4, 1.9), (0, -5.6, .5), 66, bl.kelvin(6400), 1.8, name='judge_front')
bl.light('SPOT', (-1.9, -4.6, 3.2), (-1.18, -.8, .75), 16, bl.kelvin(4200), .25, spot=22, blend=.9, name='side_sign')
for sx in (-1, 1): bl.light('AREA', (sx * 2.4, -3.6, 2.2), (sx * .6, -5.8, .4), 70, bl.kelvin(3200), .8, name='judge_rim')
for (x, y, d, col, pw) in ((108, 1258, 5.95, '#ffd9a0', 1.5), (298, 1240, 6.3, '#63ffb9', 1.4), (846, 1240, 5.95, '#ff5140', 1.9), (690, 1170, 6.3, '#5db4ff', 1.2)):
    l = bl.light('POINT', tuple(px(x, y, d)), None, pw, S.srgb(col), .12, name='glow'); l.visible_glossy = False
if BEAT == 'vote':
    for o in bpy.data.objects:
        if o.type == 'LIGHT' and o.name.startswith(('judge', 'glow', 'mat_glow')): o.data.energy *= .09
    q_ = px(476, 1500, 5.9); bl.light('SPOT', tuple(q_ + np.array([-.5, -1.6, 3.2])), tuple(q_ + np.array([0, 0, .25])), 820, bl.kelvin(4300), .10, spot=14, blend=.5, name='chairspot'); bl.light('SPOT', (-1.9, -4.6, 3.2), (-1.18, -.8, .75), 30, bl.kelvin(4200), .25, spot=22, blend=.9, name='side_sign2')
bl.unlink_light([o for o in bpy.data.objects if o.name.startswith(('rim_', 'handlight', 'side_fill'))], [o for o in bpy.data.objects if o.name.startswith(('back', 'wing', 'cglass'))])
bl.unlink_light([o for o in bpy.data.objects if o.name.startswith(('judge', 'follow', 'mat_glow', 'glow', 'L'))and o.type == 'LIGHT'], [o for o in bpy.data.objects if o.name.startswith('cglass')])
for o in bpy.data.objects:
    if o.name.startswith(('thread', 'reel', 'spool', 'flange', 'sp_')): o.visible_glossy = False
bpy.context.view_layer.update()
for o in (bpy.data.objects if HER is None else []):                     # his raised arm stays out of the mirror: one hand in there, not two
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
bl.render(f"out/{A['name']}", A['w'], A['h'], A['spp'], border=bd, look=dict(vignette=.30, lift=(.004, .004, .006)))
