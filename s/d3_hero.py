# Direction 3, the hero still: four televisions on a sofa turn round; a wooden man swears inside a giant wooden telly.
import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, bpy, math
from mathutils import Matrix, Vector
from jl import bl, sdf as S, mats as M
from d3 import showman as WM, tellies as TV, room as R
from d1 import theatre as T
A = bl.args(w=540, h=960, spp=48, name='d3', detail=.8, e='oath', fstop=5.0, crop='', view='hero')
bl.reset()
CAM = np.array([0.0, -12.0, 2.1]); TGT = np.array([0.0, 0.0, .84]); LENS = 66.0
fwd = (TGT - CAM) / np.linalg.norm(TGT - CAM); right = np.array([1.0, 0, 0]); up = np.cross(right, fwd); FPX = 1080 * LENS / 24


def px(x, y, d):
    return CAM + fwd * d + right * ((x - 540) / FPX * d) + up * ((960 - y) / FPX * d)


m = R.materials(); tm = TV.mats()
# ------------------------------------------------------------------ the giant set and the stage inside it
TY = -.75
a, b = px(66, 1262, 11.45), px(1018, 205, 11.45); oa, ob = px(146, 1178, 11.45), px(872, 272, 11.45)
R.big_tv(m, a[0], b[0], a[2], b[2], oa[0], ob[0], oa[2], ob[2], y=TY)
zf = 0.0
bl.bevel_box('stagefloor', (5, 4.2, .12), m['floor'], .01, 2, loc=(-.1, 1.6, zf - .06))
T.velvet_curtain('back', -2.4, 2.4, 2.9, zf, 5.4, 6.5, .17, m['velvet'], 4, nx=420, hem=.05)
for s, xx in ((-1, oa[0] - .10), (1, ob[0] + .44)):
    T.velvet_curtain('wing', xx - .34, xx + .34, .35, zf, 5.4, 9.5, .12, m['velvet_d'], 5 + s, nx=200, hem=.04)
for i in range(3):
    w3 = (ob[0] - oa[0] + .3) / 3; T.swag(oa[0] - .15 + w3 * i, oa[0] - .15 + w3 * (i + 1), .75, ob[2] + .16, .36, m['velvet'], m['gold'], i)
MX, MS = -.42, .93; mp = np.array([.985, 2.20, 0.0])
man, info = WM.build(A['e'], detail=A['detail'], mirror_at=(np.array([mp[0], mp[1], 1.70]) - [MX, 0, 0]) / MS); man.location = (MX, 0, -.12); man.scale = (MS,) * 3
bpy.context.view_layer.update(); hand = np.array(man.matrix_world @ (info['hand_l'] @ Vector((0, .40, 0))))
# a wall of smoked mirror tiles at the right, turned toward him
Cz = np.array([CAM[0], CAM[1], 0.0]); n = (Cz - mp) / np.linalg.norm(Cz - mp) + (np.array([MX - .06, .28, 0]) - mp) / np.linalg.norm(np.array([MX - .06, .28, 0]) - mp); n[2] = 0; n /= np.linalg.norm(n)
mir, mt = M.new('mirror'); M.out(mt, M.principled(mt, color=(.90, .84, .76), metal=1.0, rough=.012))
tang = np.array([-n[1], n[0], 0]); ang = math.atan2(tang[1], tang[0]); ts = .46
hw, z0, z1 = .445, .10, 2.98; root_m = bl.empty('tall', tuple(mp)); root_m.rotation_euler = (0, 0, math.atan2(n[0], -n[1]))
glass = g = bl.make_mesh('mir', np.array([(-hw, -.02, z0), (hw, -.02, z0), (hw, -.02, z1), (-hw, -.02, z1)]), np.array([[0, 1, 2, 3]]), mir, smooth=False); g.parent = root_m
from d1.judges import rrect as RR
f_ = bl.extrude_poly('mirf', RR(hw * 2 + .16, z1 - z0 + .16, .05, 8, 0, (z0 + z1) / 2), .07, m['brass'], .018, 4, holes=(RR(hw * 2 - .02, z1 - z0 - .02, .02, 6, 0, (z0 + z1) / 2)[::-1],)); f_.parent = root_m
bk_ = bl.bevel_box('mirb', (hw * 2, .03, z1 - z0), m['cab2'], .01, 2, loc=(0, .03, (z0 + z1) / 2)); bk_.parent = root_m
for sx in (-1, 1):
    q = bl.tube_mesh('mirfoot', [(sx * hw, -.22, .03), (sx * hw, .0, .08), (sx * hw, .25, .03)], .035, m['brass'], seg=12); q.parent = root_m
# ------------------------------------------------------------------ the room
bl.bevel_box('wall', (16, .1, 12), m['wall'], 0, 1, loc=(0, -.05, 2.5)) if False else None
V = np.array([[-8, 0, -4], [8, 0, -4], [8, 0, 9], [-8, 0, 9]], float)
hx0, hx1, hz0, hz1 = a[0] + .1, b[0] - .1, a[2] + .1, b[2] - .1                 # the wall has a hole where the set stands
wy = TY + .30
VV, QQ = [], []
for (x0, x1, z0, z1) in ((-8, hx0, -4, 9), (hx1, 8, -4, 9), (hx0, hx1, hz1, 9), (hx0, hx1, -4, hz0)):
    k = len(VV); VV += [(x0, wy, z0), (x1, wy, z0), (x1, wy, z1), (x0, wy, z1)]; QQ.append((k, k + 1, k + 2, k + 3))
bl.make_mesh('wall', np.array(VV), np.array(QQ), m['wall'], smooth=False)
bl.bevel_box('skirt', (16, .12, .42), m['cab2'], .03, 3, loc=(0, wy - .06, -1.45))
bl.bevel_box('roomfloor', (18, 12, .2), m['floor'], .01, 2, loc=(0, -6, -1.75))
# ------------------------------------------------------------------ the sofa and the four
sy = px(540, 1400, 5.75); top = px(475, 1408, 5.75)[2]; cs = [px(x, 1400, 5.75)[0] for x in (112, 294, 476, 658, 840)]
fns = R.sofa(m, top, sy[1], cs, (cs[1] - cs[0]), you=2, height=1.9, depth=.34)
for i, (nm, ink) in enumerate((('CLAUSE', '#6a2a0c'), ('CHATTY', '#0c5744'), (None, ''), ('GEM &|MINI', '#2a2f8c'), ('GROCK', '#7a0f0c'))):
    if nm: R.doily(fns[i], cs[i], top, sy[1], nm, ink, seed=i + 3)
R.caption(('FRANK LEE', 'has never told a lie'), (px(194, 0, 11.35)[0], px(0, 1092, 11.35)[2]), (px(616, 0, 11.35)[0], px(0, 948, 11.35)[2]), TY + .22, (.300, .252))
for x, z, nm in ((-.0, 0, 'x'),):
    pass


# the seat and the arms, seen from the other side
w_ = cs[1] - cs[0]
for i, cx in enumerate(cs):
    f_s = S.box((cx, -5.50, .10), (w_ / 2 - .004, .56, .24), .07)
    bl.sculpt('seatc', f_s, (cx - w_ / 2 - .05, -6.2, -.25), (cx + w_ / 2 + .05, -4.8, .45), .016, m['cord2'] if i == 2 else m['cord'], disp=lambda P, N: S.fbm(P * 2.2, 3, 14) * .016, uv=lambda P, N, cx=cx: np.stack([P[:, 0] - cx, P[:, 1]], 1))
bl.bevel_box('seatbase', (cs[-1] - cs[0] + w_, 1.02, .75), m['cord'], .05, 4, loc=((cs[0] + cs[-1]) / 2, -5.52, -.48))
for sx, cx in ((-1, cs[0] - w_ / 2 - .13), (1, cs[-1] + w_ / 2 + .13)):
    bl.sculpt('arm', S.union(S.cone((cx, -6.1, .52), (cx, -4.98, .52), .17, .17), S.box((cx, -5.54, -.10), (.15, .58, .62), .08), k=.06), (cx - .35, -6.5, -.85), (cx + .35, -4.6, .80), .018, m['cord'], disp=lambda P, N: S.fbm(P * 2.2, 3, 15) * .016, uv=lambda P, N, cx=cx: np.stack([P[:, 0] - cx + P[:, 2] * .0, P[:, 1]], 1))
for sx in (cs[0] - .1, cs[-1] + .1):
    for yy in (-5.95, -5.1): bl.tube_mesh('sleg', [(sx, yy, -.82), (sx, yy, -1.2), (sx, yy, -1.62)], np.array([.06, .05, .035]), m['cab2'], seg=16)
VW = A['view']; Y0 = 180 if VW in ('stage', 'panel') else 0


def put(root, p, sc, yaw, pitch=0, roll=0):
    root.location = [float(v) for v in p]; root.scale = (sc,) * 3; root.rotation_euler = (math.radians(pitch), math.radians(roll), math.radians(yaw + Y0))


put(TV.clause(tm, 'polite', .12, 2.1, tick=VW != 'hero'), px(144, 1262, 6.55), .66, 8, 4, -3)
put(TV.chatty(tm, 'hype', .12, 1.45, tail=1), px(332, 1232, 6.9), .69, 5, 4, 5)
gmr, (hg, hm) = TV.gemmini(tm, 'wow', 'doubt', .12, 1.5); put(gmr, px(650, 1268, 6.75), .70, -6, 3, 0); hg.rotation_euler = (math.radians(4), math.radians(7), math.radians(-6)); hm.rotation_euler = (math.radians(-2), math.radians(-12), math.radians(58))
put(TV.grock(tm, 'smirk', .10, 1.6), px(842, 1262, 6.5), .68, -12, 3, 4)
# YOU in neon on your cushion, and the remote
ne = M.emit('neon', (1.0, .36, .24), 3.6); p = px(476, 1466, 5.45)
R.neon('you', R.YOU_NEON, .031, ne, (p[0], p[1] - .02, p[2]), .138, m['chrome'])
R.remote(m, tuple(px(474, 1352, 5.76)), (-24, 10, 6), .78)
l = bl.light('POINT', tuple(px(475, 1470, 5.25)), None, 9, (1, .40, .25), .15, name='neonlight'); l.visible_glossy = False
def toaster(d):
    d.rounded_rectangle((45, 95, 155, 185), 18, fill=(150, 60, 40)); d.rectangle((60, 70, 85, 100), fill=(225, 190, 130)); d.rectangle((112, 62, 138, 100), fill=(225, 190, 130)); d.ellipse((70, 120, 86, 136), fill=(20, 16, 14)); d.ellipse((112, 120, 128, 136), fill=(20, 16, 14)); d.arc((78, 128, 122, 168), 20, 160, fill=(20, 16, 14), width=5)
bl.light('POINT', tuple(px(-120, 900, 8.0)), None, 11, (1, .55, .22), .5, name='offlamp'); bl.light('AREA', (0, -3.2, 5.0), (0, -.5, 2.4), 8, (.95, .70, .55), 3.0, name='wall_wash')
# ------------------------------------------------------------------ light
bl.world((.020, .018, .030), .6)
bl.light('SPOT', (-1.0, .15, 3.85), (-.30, .1, 1.7), 300, bl.kelvin(4600), .14, spot=74, blend=1.0, name='key')
bl.light('SPOT', (-.75, -6.6, 3.1), (MX + .05, 0, 1.95), 1850, bl.kelvin(4600), .45, spot=25, blend=.75, name='front')
bl.light('SPOT', (.20, 2.40, 3.30), tuple(hand), 210, bl.kelvin(5400), .10, spot=26, blend=.7, name='handlight')
bl.light('AREA', (1.0, 2.3, 4.2), (-.2, 0, 2.0), 34, bl.kelvin(6500), .8, name='rim').visible_glossy = False
bl.light('AREA', (-1.4, 1.8, 3.6), (-.2, 0, 1.6), 90, (1, .55, .28), .7, name='rim2')
bl.light('AREA', (-.2, 1.8, 4.6), (-.2, 2.9, 1.6), 95, (.5, .95, 1), 2.0, size_y=.5, name='curt')
bl.light('AREA', (-.2, -1.1, 2.0), (-.1, -5.4, .6), 135, (.52, .86, 1.0), 2.4, size_y=2.2, name='spill').visible_glossy = False
bl.light('AREA', (-1.4, -9.2, 4.4), (-.1, -5.4, .5), 92, bl.kelvin(5000), 2.2, name='room_top')
bl.light('AREA', (1.8, -10.5, 1.9), (0, -5.6, .5), 60, bl.kelvin(6800), 1.8, name='room_front')
for (x, y, d, col, pw) in ((128, 1250, 6.2, '#ffd9a0', .9), (318, 1230, 6.5, '#63ffb9', .7), (850, 1250, 6.1, '#ff5140', 1.0), (700, 1215, 6.4, '#5db4ff', .7), (585, 1300, 6.4, '#c79bff', .4)):
    g = bl.light('POINT', tuple(px(x, y, d)), None, pw, S.srgb(col), .12, name='glow'); g.visible_glossy = False
bl.unlink_light([o for o in bpy.data.objects if o.type == 'LIGHT'], [glass])
ck = bl.make_mesh('card', np.array([[-4, -.56, -1], [4, -.56, -1], [4, -.56, 6], [-4, -.56, 6]], float), np.array([[0, 1, 2, 3]]), M.plain('card', (.012, .020, .024), .9, spec=0), smooth=False)      # seen only in the mirror: a plain dark room behind him
ck.visible_camera = ck.visible_diffuse = ck.visible_shadow = ck.visible_transmission = False
for o in bpy.data.objects:
    if o.name.startswith(('cband', 'cbar', 'cap')): o.visible_glossy = False
bpy.context.view_layer.update()
armx = [o for o in bpy.data.objects if o.type == 'MESH' and o.name.startswith(('palm', 'kn', 'phal', 'ball', 'pin', 'wristball', 'uarm', 'farm', 's_cuff', 'limb'))]
for o in armx:                                                                   # his raised arm stays out of the mirror: one hand in there, not two
    bx = [o.matrix_world @ Vector(c_) for c_ in o.bound_box]
    if sum(v_.x for v_ in bx) / 8 < MX - .40 and sum(v_.y for v_ in bx) / 8 > -2: o.visible_glossy = False
for o in bpy.data.objects:
    if o.name.startswith('s_bow'): o.visible_glossy = False
# the glass of the tube: two faint streaks and a line of light along its top edge
gst, t_ = M.new('tubeglass'); tr_ = M.nd(t_, 'ShaderNodeBsdfTransparent'); em_ = M.nd(t_, 'ShaderNodeEmission', {0: (.85, .97, 1, 1), 1: 1.0}); M.out(t_, M.nd(t_, 'ShaderNodeMixShader', {0: .055, 1: tr_, 2: em_}))
gw1, gz1 = ob[0], ob[2]; gy = TY + .20                                            # only across the top right corner, behind the rim, clear of him and the mirror
for pts_ in (((-.62, .30), (-.34, .30), (.30, -.42), (.30, -.74)), ((-.20, .30), (-.10, .30), (.30, -.15), (.30, -.26))):
    q = bl.make_mesh('tubestreak', np.array([(gw1 + x_, gy, gz1 + z_) for x_, z_ in pts_]), np.array([[0, 1, 2, 3]]), gst, smooth=False); q.visible_shadow = q.visible_diffuse = q.visible_glossy = False
cam = bl.camera(tuple(CAM), tuple(TGT), LENS, fstop=A['fstop'], focus=10.2)
for nm, q in (('man top', (-.22, 0, 3.5)), ('feet', (-.22, 0, 0)), ('hand', tuple(hand)), ('mirror', tuple(mp + [0, 0, 2]))):
    bl.log('AT', nm, [round(v) for v in bl.project(cam, q, 1080, 1920)])
if VW != 'hero':
    if VW in ('stage', 'panel'):
        for o in bpy.data.objects:
            if o.name.startswith(('back', 'swag', 'braid', 'fringe', 'mir', 'tall', 'cband', 'cbar', 'cap')): o.visible_camera = False
        bl.light('AREA', (0, -2.2, 2.4), (0, -5.6, .6), 150, bl.kelvin(4200), 2.2, name='tv_to_sofa'); bl.light('AREA', (1.2, 2.4, 2.6), (MX, 0, 1.7), 50, bl.kelvin(5200), .8, name='back_key')
        o = bl.make_mesh('farwall', np.array([[-9, -15, -4], [9, -15, -4], [9, -15, 9], [-9, -15, 9]], float), np.array([[0, 1, 2, 3]]), m['wall'], smooth=False)
        R.standard_lamp(m, 2.6, -13.2, 1.9, .55, .65, 60, floor=-1.75)
        cam.location = (.38, 4.1, 2.6); tg = Vector((.30, -5.4, .62)); cam.data.lens = 38; cam.data.dof.focus_distance = 5.0; cam.data.dof.aperture_fstop = 2.2
    if VW == 'panel':
        cam.location = (-.05, -1.60, 1.55); tg = Vector((-.06, -5.6, .40)); cam.data.lens = 36; cam.data.dof.focus_distance = 4.0; cam.data.dof.aperture_fstop = 2.8
    if VW == 'row':
        cam.location = (-2.15, -8.9, 1.75); tg = Vector((.95, -2.4, .95)); cam.data.lens = 44; cam.data.dof.focus_distance = 4.6; cam.data.dof.aperture_fstop = 2.6
    cam.rotation_euler = (tg - cam.location).to_track_quat('-Z', 'Y').to_euler()
if A['view'] == 'hero': bl.safe_check(cam, prefixes=('clause_face', 'chatty_face', 'grock_face', 'gem_face', 'mini_face', 'clause2_face', 'chatty2_face', 'grock2_face', 'gem2_face', 'mini2_face', 'clause_tv', 'chatty_tv', 'grock_tv', 'gem_tv', 'mini_tv', 'ledboard', 'you', 's_skull', 't_head', 'head', 'hand_r', 's_hair', 't_hair', 'wave'))
bd = tuple(float(v) for v in A['crop'].split(',')) if A['crop'] else None
bl.render(f"out/{A['name']}", A['w'], A['h'], A['spp'], border=bd, look=dict(vignette=.34, sat=1.10))
