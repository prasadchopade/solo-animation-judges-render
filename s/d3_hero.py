# Direction 3, the hero still: four televisions on a sofa turn round; a wooden man swears inside a giant wooden telly.
import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, bpy, math
from mathutils import Matrix, Vector
from jl import bl, sdf as S, mats as M
from d3 import woodman as WM, tellies as TV, room as R
from d1 import theatre as T
A = bl.args(w=540, h=960, spp=48, name='d3', detail=.8, e='oath', fstop=2.8, crop='')
bl.reset()
CAM = np.array([0.0, -12.0, 2.1]); TGT = np.array([0.0, 0.0, .84]); LENS = 66.0
fwd = (TGT - CAM) / np.linalg.norm(TGT - CAM); right = np.array([1.0, 0, 0]); up = np.cross(right, fwd); FPX = 1080 * LENS / 24


def px(x, y, d):
    return CAM + fwd * d + right * ((x - 540) / FPX * d) + up * ((960 - y) / FPX * d)


m = R.materials(); tm = TV.mats()
# ------------------------------------------------------------------ the giant set and the stage inside it
TY = -.75
a, b = px(92, 1262, 11.45), px(988, 205, 11.45); oa, ob = px(146, 1178, 11.45), px(822, 272, 11.45)
R.big_tv(m, a[0], b[0], a[2], b[2], oa[0], ob[0], oa[2], ob[2], y=TY)
zf = 0.0
bl.bevel_box('stagefloor', (5, 4.2, .12), m['floor'], .01, 2, loc=(-.1, 1.6, zf - .06))
T.velvet_curtain('back', -2.4, 2.4, 2.9, zf, 5.4, 6.5, .17, m['velvet'], 4, nx=420, hem=.05)
for s, xx in ((-1, oa[0] - .10), (1, ob[0] + .30)):
    T.velvet_curtain('wing', xx - .34, xx + .34, .35, zf, 5.4, 9.5, .12, m['velvet_d'], 5 + s, nx=200, hem=.04)
for i in range(3):
    w3 = (ob[0] - oa[0] + .3) / 3; T.swag(oa[0] - .15 + w3 * i, oa[0] - .15 + w3 * (i + 1), .75, ob[2] + .16, .50, m['velvet'], m['gold'], i)
MX, MS = -.36, .86; mp = np.array([.84, 1.30, 0.0])
man, info = WM.build(A['e'], detail=A['detail'], mirror_at=(np.array([mp[0], mp[1], 1.70]) - [MX, 0, 0]) / MS); man.location = (MX, 0, 0); man.scale = (MS,) * 3
bpy.context.view_layer.update(); hand = np.array(man.matrix_world @ (info['hand_l'] @ Vector((0, .40, 0))))
# a wall of smoked mirror tiles at the right, turned toward him
n = (CAM - mp) / np.linalg.norm(CAM - mp) + (np.array([hand[0], hand[1], 0]) - mp) / np.linalg.norm(np.array([hand[0], hand[1], 0]) - mp); n[2] = 0; n /= np.linalg.norm(n)
mir, mt = M.new('mirror'); M.out(mt, M.principled(mt, color=(.90, .84, .76), metal=1.0, rough=.012))
tang = np.array([-n[1], n[0], 0]); ang = math.atan2(tang[1], tang[0]); ts = .46
VV, QQ = [], []; tw_, th_ = .74, 1.18
for i in range(2):
    for j in range(3):
        c = mp + tang * ((i - .5) * (tw_ + .012)) + np.array([0, 0, zf + th_ / 2 + j * (th_ + .012) - .10]); k = len(VV)
        VV += [c - tang * tw_ / 2 - [0, 0, th_ / 2], c + tang * tw_ / 2 - [0, 0, th_ / 2], c + tang * tw_ / 2 + [0, 0, th_ / 2], c - tang * tw_ / 2 + [0, 0, th_ / 2]]; QQ.append((k, k + 1, k + 2, k + 3))
bl.make_mesh('tiles', np.array(VV) + n * .005, np.array(QQ), mir, smooth=False)
fr = mp + n * -.03; q = bl.bevel_box('tileback', (3 * ts + .08, .03, 8 * ts + .12), m['brass'], .01, 2, loc=(fr[0], fr[1], zf + 4 * ts), rot=(0, 0, math.degrees(ang)))
# a microphone on a curly lead, hanging
ml = np.array([.40, -.35, 3.02]); bl.lathe('mic', [(.001, -.17), (.075, -.16), (.092, -.11), (.092, -.02), (.075, .02), (.060, .05), (.050, .16), (.001, .17)][::-1], m['chrome'], seg=48, loc=tuple(ml))
bl.tube_mesh('micw', [tuple(ml + [0, 0, .16]), tuple(ml + [.01, 0, .8]), tuple(ml + [.0, 0, 2.2])], .016, M.plain('mw', (.02, .02, .02), .5), seg=10)
# ------------------------------------------------------------------ the room
bl.bevel_box('wall', (16, .1, 12), m['wall'], 0, 1, loc=(0, -.05, 2.5)) if False else None
V = np.array([[-8, 0, -4], [8, 0, -4], [8, 0, 9], [-8, 0, 9]], float)
hx0, hx1, hz0, hz1 = a[0] + .1, b[0] - .1, a[2] + .1, b[2] - .1                 # the wall has a hole where the set stands
wy = TY + .30
VV, QQ = [], []
for (x0, x1, z0, z1) in ((-8, hx0, -4, 9), (hx1, 8, -4, 9), (hx0, hx1, hz1, 9), (hx0, hx1, -4, hz0)):
    k = len(VV); VV += [(x0, wy, z0), (x1, wy, z0), (x1, wy, z1), (x0, wy, z1)]; QQ.append((k, k + 1, k + 2, k + 3))
bl.make_mesh('wall', np.array(VV), np.array(QQ), m['wall'], smooth=False)
bl.bevel_box('roomfloor', (18, 12, .2), m['floor'], .01, 2, loc=(0, -6, -1.75))
# ------------------------------------------------------------------ the sofa and the four
sy = px(540, 1400, 5.75); top = px(475, 1408, 5.75)[2]; cs = [px(x, 1400, 5.75)[0] for x in (101, 288, 475, 662, 849)]
fns = R.sofa(m, top, sy[1], cs, (cs[1] - cs[0]), you=2, height=1.9, depth=.34)
for i, (nm, ink) in enumerate((('CLAUSE', '#8a3b12'), ('CHATTY', '#14705a'), (None, ''), ('GEM|& MINI', '#3a3f9e'), ('GROCK', '#8c1511'))):
    if nm: R.doily(fns[i], cs[i], top, sy[1], nm, ink, seed=i + 3)
R.caption('HAS NEVER TOLD A LIE', (px(205, 0, 11.35)[0], px(0, 1074, 11.35)[2]), (px(735, 0, 11.35)[0], px(0, 1016, 11.35)[2]), TY + .22, .235)
for x, z, nm in ((-.0, 0, 'x'),):
    pass


def put(root, p, sc, yaw, pitch=0, roll=0):
    root.location = [float(v) for v in p]; root.scale = (sc,) * 3; root.rotation_euler = (math.radians(pitch), math.radians(roll), math.radians(yaw))


put(TV.clause(tm, 'polite', .12), px(150, 1262, 6.55), .72, 10, 4, -3)
put(TV.chatty(tm, 'hype', .12, tail=1), px(322, 1232, 6.9), .70, 5, 4, 5)
gmr, (hg, hm) = TV.gemmini(tm, 'wow', 'doubt', .12); put(gmr, px(655, 1268, 6.75), .70, -6, 3, 0); hg.rotation_euler = (math.radians(4), math.radians(7), math.radians(-6)); hm.rotation_euler = (math.radians(-2), math.radians(-12), math.radians(12))
put(TV.grock(tm, 'roast', .15), px(850, 1262, 6.5), .68, -12, 3, 4)
# YOU in neon on your cushion, and the remote
ne = M.emit('neon', (1.0, .36, .24), 14); p = px(476, 1480, 5.45)
R.neon('you', R.YOU_NEON, .034, ne, (p[0], p[1] - .02, p[2]), .196, m['chrome'])
R.remote(m, tuple(px(470, 1352, 5.80)), (-14, 12, 8), .62)
l = bl.light('POINT', tuple(px(475, 1470, 5.25)), None, 9, (1, .40, .25), .15, name='neonlight'); l.visible_glossy = False
R.lava_lamp(m, (px(880, 205, 11.35)[0], TY + .25, b[2] - .01), .66)
def toaster(d):
    d.rounded_rectangle((45, 95, 155, 185), 18, fill=(150, 60, 40)); d.rectangle((60, 70, 85, 100), fill=(225, 190, 130)); d.rectangle((112, 62, 138, 100), fill=(225, 190, 130)); d.ellipse((70, 120, 86, 136), fill=(20, 16, 14)); d.ellipse((112, 120, 128, 136), fill=(20, 16, 14)); d.arc((78, 128, 122, 168), 20, 160, fill=(20, 16, 14), width=5)
R.frame(m, (px(230, 205, 11.35)[0], TY + .15, b[2] + .24), .40, .48, -4, toaster)
bl.light('POINT', tuple(px(-120, 900, 8.0)), None, 38, (1, .55, .22), .5, name='offlamp'); bl.light('AREA', (0, -3.2, 5.0), (0, -.5, 2.4), 24, (1, .62, .34), 3.0, name='wall_wash')
# ------------------------------------------------------------------ light
bl.world((.020, .018, .030), .6)
bl.light('SPOT', (-1.15, -.45, 4.05), (-.22, 0, 1.9), 380, bl.kelvin(4600), .14, spot=74, blend=1.0, name='key')
bl.light('SPOT', (-.75, -6.6, 3.1), (MX + .05, 0, 1.95), 1500, bl.kelvin(4500), .45, spot=25, blend=.75, name='front')
bl.light('SPOT', (.9, 2.5, 3.5), tuple(hand), 190, bl.kelvin(5200), .25, spot=34, blend=.8, name='handlight')
bl.light('AREA', (1.0, 2.3, 4.2), (-.2, 0, 2.0), 120, bl.kelvin(6500), .8, name='rim')
bl.light('AREA', (-1.4, 1.8, 3.6), (-.2, 0, 1.6), 90, (1, .55, .28), .7, name='rim2')
bl.light('AREA', (-.2, 1.8, 4.6), (-.2, 2.9, 1.6), 60, (.5, .95, 1), 2.0, size_y=.5, name='curt')
bl.light('AREA', (-.2, -1.3, 2.0), (-.1, -5.4, .6), 60, bl.kelvin(4300), 2.4, size_y=2.2, name='spill')
bl.light('AREA', (-1.4, -9.2, 4.4), (-.1, -5.4, .5), 92, bl.kelvin(5000), 2.2, name='room_top')
bl.light('AREA', (1.8, -10.5, 1.9), (0, -5.6, .5), 60, bl.kelvin(6800), 1.8, name='room_front')
for (x, y, d, col, pw) in ((128, 1250, 6.2, '#ffd9a0', 2.0), (318, 1230, 6.5, '#63ffb9', 1.9), (850, 1250, 6.1, '#ff5140', 2.4), (700, 1215, 6.4, '#5db4ff', 1.5), (585, 1300, 6.4, '#c79bff', .9)):
    g = bl.light('POINT', tuple(px(x, y, d)), None, pw, S.srgb(col), .12, name='glow'); g.visible_glossy = False
cam = bl.camera(tuple(CAM), tuple(TGT), LENS, fstop=A['fstop'], focus=10.2)
for nm, q in (('man top', (-.22, 0, 3.5)), ('feet', (-.22, 0, 0)), ('hand', tuple(hand)), ('mirror', tuple(mp + [0, 0, 2]))):
    bl.log('AT', nm, [round(v) for v in bl.project(cam, q, 1080, 1920)])
bd = tuple(float(v) for v in A['crop'].split(',')) if A['crop'] else None
bl.render(f"out/{A['name']}", A['w'], A['h'], A['spp'], border=bd, look=dict(vignette=.34, sat=1.10))
