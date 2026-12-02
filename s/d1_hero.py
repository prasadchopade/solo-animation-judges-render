# Direction 1, the hero still: behind your own chair, the four machines turn round, he swears he's never lied.
import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, bpy, math
from mathutils import Matrix, Vector
from jl import bl, sdf as S, mats as M
from d1 import frank, frank_head as FH, frank_body as FB, judges as J, theatre as T
A = bl.args(w=540, h=960, spp=48, name='d1', detail=.7, fur=.7, e='oath', fstop=2.6, look=0, crop='')
bl.reset()
CAM = np.array([0.0, -12.0, 2.1]); TGT = np.array([0.0, 0.0, .66]); LENS = 66.0
fwd = (TGT - CAM) / np.linalg.norm(TGT - CAM); right = np.array([1.0, 0, 0]); up = np.cross(right, fwd); FPX = 1080 * LENS / 24


def px(x, y, d):
    return CAM + fwd * d + right * ((x - 540) / FPX * d) + up * ((960 - y) / FPX * d)


m = T.build(T.materials(), CAM)
# ------------------------------------------------------------------ the man
MIR = np.array([1.14, 1.55, 2.00]); MX = -.28
man, info = FB.build(FH.expr(A['e']), pose='oath', detail=A['detail'], fur=A['fur'], mirror_at=MIR - np.array([MX, 0, 0]))
man.location = (MX, 0, 0); man.scale = (.97,) * 3
bpy.context.view_layer.update()
hand = np.array(man.matrix_world @ (info['hand_l'] @ Vector((0, .42, 0))))
T.mirror(tuple(MIR), CAM, hand, .64, m, 18, 13, curve=13.0)
T.easel(m, (-1.34, -.75, 0), ['NEVER', 'TOLD', 'A LIE'], .76, .74, 10, size=.205)
# a chalk cross where he should stand
ch = M.plain('chalk', (.80, .78, .72), .95, bump_s=.5, scale=6)
# ------------------------------------------------------------------ the judges, turned round to look at you
jm = J.mats()


def put(root, p, sc, yaw, pitch=0, roll=0):
    root.location = [float(a) for a in p]; root.scale = (sc,) * 3; root.rotation_euler = (math.radians(pitch), math.radians(roll), math.radians(yaw))


JG = [('CLAUSE', 112, 1300, 6.3, .76, '#8a6a35', '#e9ddc2', '#3a2417', .60), ('CHATTY', 296, 1238, 7.15, .74, '#2d7f6d', '#dff2e6', '#14503f', .52), ('GEM|& MINI', 630, 1292, 7.0, .74, '#41479c', '#e6e2f4', '#2c2a6e', .42), ('GROCK', 850, 1300, 6.2, .70, '#5a1a17', '#17120f', '#e8452f', .62)]
for i, (nm, x, y, d, sc, paint, board, ink, bw) in enumerate(JG):
    p = px(x, y, d); cs = sc * 1.0; c_ = T.name_chair(m, nm, paint, board, ink, seed=i + 3, w=bw); c_.scale = (cs,) * 3
    c_.location = (float(p[0]), float(p[1]) - .03, float(p[2]) - .985 * sc); c_.rotation_euler = (0, 0, math.radians((-7, 4, -3, 8)[i]))
r, h = J.clause(jm, 'polite', .12); put(r, px(112, 1300, 6.3) + [0, .12, 0], .76, 172); h.rotation_euler = (math.radians(2), math.radians(-4), math.radians(-172 + 20))
r, h = J.chatty(jm, 'hype', .12, tail=1); put(r, px(296, 1238, 7.15) + [0, .12, 0], .74, 176); h.rotation_euler = (math.radians(3), math.radians(7), math.radians(-176 + 10))
r, (hg, hm) = J.gemmini(jm, 'wow', 'doubt', .12); put(r, px(634, 1292, 7.0) + [0, .12, 0], .74, -8); hg.rotation_euler = (math.radians(4), math.radians(8), math.radians(8 - 6)); hm.rotation_euler = (math.radians(-2), math.radians(-8), math.radians(8 + 40))
r, h = J.grock(jm, 'roast', .15); put(r, px(850, 1300, 6.2) + [0, .12, 0], .70, 188); h.rotation_euler = (math.radians(0), math.radians(-5), math.radians(-188 - 10))
# ------------------------------------------------------------------ your chair
c = T.chair(m, power=20); sc = .56; p = px(464, 1440, 5.2)
c.scale = (sc,) * 3; c.location = [float(a) for a in (p - np.array([0, -.285, .455]) * sc)]; c.rotation_euler = (0, 0, math.radians(-5))
# the desk beyond them
dk = px(480, 1440, 8.3); bl.bevel_box('desk', (5.0, .55, .09), m['boards'], .02, 3, loc=(0, dk[1], dk[2]))
bl.bevel_box('deskfront', (5.0, .06, .9), m['apron'], .02, 3, loc=(0, dk[1] + .2, dk[2] - .5))
bl.bevel_box('tabletop', (16, 9, .2), m['table'], .02, 2, loc=(0, -6.5, -1.02))
bl.light('AREA', (0, -5.0, -.55), (0, -6.2, -.4), 26, bl.kelvin(2900), 3.5, size_y=.6, name='low_glow')
# ------------------------------------------------------------------ light
bl.world((.030, .030, .045), .55)
lamp = np.array([-1.30, -2.4, 3.95]); aim = np.array([-.26, 0, 1.75])
T.thimble_lamp(tuple(lamp), tuple(aim), m, 0, 1.0)
bl.tube_mesh('wire', S.catmull([tuple(lamp + [0, .02, .05]), tuple(lamp + [-.05, .15, .55]), tuple(lamp + [.1, .2, 2.4])], 10), .018, m['thimble'])
bl.light('SPOT', tuple(lamp + (aim - lamp) * .10), tuple(aim), 720, bl.kelvin(4200), .16, spot=64, blend=1.0, name='key')
bl.light('AREA', (-2.6, -6.5, 3.6), (-.2, 0, 2.0), 60, bl.kelvin(4600), 1.6, name='keyfill')
bl.light('AREA', (-3.2, -5.2, 1.2), (-.9, 0, 1.6), 70, bl.kelvin(4200), 1.4, name='low_fill')
bl.light('AREA', (1.9, 2.0, 4.4), (-.2, 0, 2.0), 260, bl.kelvin(6800), 1.0, name='rim_cool')
bl.light('AREA', (-2.4, 2.0, 2.9), (-.2, 0, 1.6), 150, (1, .36, .22), .9, name='rim_red')
bl.light('AREA', (0, 1.9, 5.6), (0, 2.9, 1.6), 46, (1, .50, .42), 3.0, size_y=.6, name='curtain_wash')
bl.light('AREA', (-1.5, -8.2, 4.6), (0, -5.6, .4), 250, bl.kelvin(5800), 2.2, name='judge_top')
bl.light('AREA', (1.6, -10.4, 1.9), (0, -5.6, .5), 95, bl.kelvin(6800), 1.8, name='judge_front')
bl.light('AREA', (2.3, -3.6, 2.3), (.4, -5.8, .4), 60, bl.kelvin(3200), .8, name='judge_rim_r')
bl.light('AREA', (-2.3, -3.6, 2.3), (-.6, -5.8, .4), 60, bl.kelvin(3200), .8, name='judge_rim_l')
bl.light('AREA', (0, -2.8, 1.4), (0, -6.0, .5), 55, bl.kelvin(3000), 3.4, size_y=.8, name='stage_spill')
for (x, y, d, col, pw) in ((140, 1300, 6.0, '#ffd9a0', 2.4), (338, 1232, 7.0, '#63ffb9', 2.2), (846, 1300, 5.9, '#ff5140', 3.0), (675, 1180, 6.9, '#5db4ff', 1.8)):
    l = bl.light('POINT', tuple(px(x, y, d)), None, pw, S.srgb(col), .12, name='glow'); l.visible_glossy = False
T.beam(lamp, aim + (aim - lamp) * .42, .10, 1.28, T.beam_mat('beam', (1, .62, .34), .055, 2.2))
# dust in the beam
rng = np.random.default_rng(4); dm = M.emit('dust', (1, .85, .65), .9)
V, Q = [], []
cube = np.array([[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]]) * 1.0; tri = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]])
for i in range(90):
    f = rng.random() ** .8; r_ = .10 + 1.0 * f; a = rng.random() * 6.28; rr = r_ * np.sqrt(rng.random())
    pos = lamp + (aim - lamp) * f * 1.25 + np.array([rr * np.cos(a), rr * np.sin(a) * .6, rr * np.sin(a) * .5]); V.append(pos + cube * rng.uniform(.0012, .0034)); Q.append(tri + i * 6)
bl.make_mesh('dust', np.concatenate(V), np.concatenate(Q), dm, smooth=False)
cam = bl.camera(tuple(CAM), tuple(TGT), LENS, fstop=A['fstop'], focus=float(10.0))
for nm, p in (('man top', (-.26, 0, 3.4)), ('man feet', (-.26, 0, 0)), ('oath hand', (-1.3, -.35, 2.6)), ('mirror', tuple(MIR)), ('sign', tuple(px(478, 1425, 5.0)))):
    bl.log('AT', nm, [round(v) for v in bl.project(cam, p, 1080, 1920)])
bd = tuple(float(v) for v in A['crop'].split(',')) if A['crop'] else None
bl.render(f"out/{A['name']}", A['w'], A['h'], A['spp'], border=bd)
