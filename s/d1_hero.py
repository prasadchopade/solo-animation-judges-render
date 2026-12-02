# Direction 1, the hero still: behind your own chair, the four machines turn round, he swears he's never lied.
import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, bpy, math
from mathutils import Matrix, Vector
from jl import bl, sdf as S, mats as M
from d1 import frank, frank_head as FH, frank_body as FB, judges as J, theatre as T
A = bl.args(w=540, h=960, spp=48, name='d1', detail=.7, fur=.7, e='smug', fstop=1.9, look=0, crop='')
bl.reset()
CAM = np.array([0.0, -12.0, 2.1]); TGT = np.array([0.0, 0.0, .84]); LENS = 66.0
fwd = (TGT - CAM) / np.linalg.norm(TGT - CAM); right = np.array([1.0, 0, 0]); up = np.cross(right, fwd); FPX = 1080 * LENS / 24


def px(x, y, d):
    return CAM + fwd * d + right * ((x - 540) / FPX * d) + up * ((960 - y) / FPX * d)


m = T.build(T.materials(), CAM)
# ------------------------------------------------------------------ the man
man, info = FB.build(FH.expr(A['e']), pose='oath', detail=A['detail'], fur=A['fur'])
man.location = (-.26, 0, 0)
bpy.context.view_layer.update()
hand = np.array(man.matrix_world @ (info['hand_l'] @ Vector((0, .35, 0))))
T.mirror((1.16, 1.70, 2.06), CAM, hand, .57, m, 16, 15)
T.tea_strainer_mic(m, (.62, -.55, 6.2), (.60, -.60, 2.98))
# a chalk cross where he should stand
ch = M.plain('chalk', (.80, .78, .72), .95, bump_s=.5, scale=6)
# ------------------------------------------------------------------ the judges, turned round to look at you
jm = J.mats()


def put(root, p, sc, yaw, pitch=0, roll=0):
    root.location = [float(a) for a in p]; root.scale = (sc,) * 3; root.rotation_euler = (math.radians(pitch), math.radians(roll), math.radians(yaw))


r, h = J.clause(jm, 'polite', .12); put(r, px(138, 1285, 6.3), .80, 158)
h.rotation_euler = (math.radians(2), math.radians(-3), math.radians(-158 + 10))
r, h = J.chatty(jm, 'hype', .12, tail=1); put(r, px(338, 1200, 7.3), .78, 172); h.rotation_euler = (math.radians(3), math.radians(6), math.radians(-172 + 6))
r, h = J.grock(jm, 'roast', .15); put(r, px(616, 1216, 7.1), .80, 188); h.rotation_euler = (math.radians(0), math.radians(-4), math.radians(-188 - 6))
r, (hg, hm) = J.gemmini(jm, 'wow', 'doubt', .12); put(r, px(802, 1290, 6.3), .74, -14)
hg.rotation_euler = (math.radians(4), math.radians(8), math.radians(14 - 8)); hm.rotation_euler = (math.radians(-2), math.radians(-10), math.radians(14 + 12))
# ------------------------------------------------------------------ your chair
c = T.chair(m, power=14); sc = .66; p = px(470, 1432, 5.2)
c.scale = (sc,) * 3; c.location = [float(a) for a in (p - np.array([0, -.285, .455]) * sc)]; c.rotation_euler = (0, 0, math.radians(-5))
# the desk beyond them
dk = px(480, 1440, 8.3); bl.bevel_box('desk', (5.0, .55, .09), m['boards'], .02, 3, loc=(0, dk[1], dk[2]))
bl.bevel_box('deskfront', (5.0, .06, .9), m['apron'], .02, 3, loc=(0, dk[1] + .2, dk[2] - .5))
# near things, soft: pins and a tape measure say how small this is
bookm = T.painted_wood('book', S.srgb('#5a1f1a'), wear=.3, scale=.7)
b0 = px(540, 1880, 4.3); bl.bevel_box('book', (6, 1.3, .5), bookm, .04, 4, loc=(0, b0[1] - .35, b0[2] - .28))
T.tape_measure(m, [(-2.2, b0[1] - .9, b0[2] + .02), (-1.1, b0[1] - .25, b0[2] + .03), (-.2, b0[1] - .05, b0[2] + .03), (.7, b0[1] - .35, b0[2] + .03), (1.8, b0[1] - .2, b0[2] + .03)], .22)
q = px(1000, 1860, 4.0); T.pin((q[0], q[1], b0[2] - .1), .42, '#d94436', (4, 8)); q = px(1060, 1830, 4.4); T.pin((q[0], q[1], b0[2] - .1), .50, '#2f8f86', (-4, -5)); q = px(40, 1850, 4.0); T.pin((q[0], q[1], b0[2] - .1), .42, '#e0a52d', (5, -8))
# ------------------------------------------------------------------ light
bl.world((.030, .030, .045), .55)
lamp = np.array([-1.30, -2.4, 3.95]); aim = np.array([-.26, 0, 1.75])
T.thimble_lamp(tuple(lamp), tuple(aim), m, 0, 1.0)
bl.tube_mesh('wire', S.catmull([tuple(lamp + [0, .02, .05]), tuple(lamp + [-.05, .15, .55]), tuple(lamp + [.1, .2, 2.4])], 10), .018, m['thimble'])
bl.light('SPOT', tuple(lamp + (aim - lamp) * .10), tuple(aim), 560, bl.kelvin(4200), .16, spot=48, blend=.6, name='key')
bl.light('AREA', (-2.6, -6.5, 3.6), (-.2, 0, 2.0), 95, bl.kelvin(4600), 1.6, name='keyfill')
bl.light('AREA', (1.9, 2.0, 4.4), (-.2, 0, 2.0), 260, bl.kelvin(6800), 1.0, name='rim_cool')
bl.light('AREA', (-2.4, 2.0, 2.9), (-.2, 0, 1.6), 150, (1, .36, .22), .9, name='rim_red')
bl.light('AREA', (0, 1.9, 5.6), (0, 2.9, 1.6), 46, (1, .50, .42), 3.0, size_y=.6, name='curtain_wash')
bl.light('AREA', (-1.5, -8.2, 4.6), (0, -5.6, .4), 120, bl.kelvin(5200), 2.2, name='judge_top')
bl.light('AREA', (1.6, -10.4, 1.9), (0, -5.6, .5), 36, bl.kelvin(6500), 1.8, name='judge_front')
bl.light('AREA', (2.3, -3.6, 2.3), (.4, -5.8, .4), 60, bl.kelvin(3200), .8, name='judge_rim_r')
bl.light('AREA', (-2.3, -3.6, 2.3), (-.6, -5.8, .4), 60, bl.kelvin(3200), .8, name='judge_rim_l')
bl.light('AREA', (0, -2.8, 1.4), (0, -6.0, .5), 55, bl.kelvin(3000), 3.4, size_y=.8, name='stage_spill')
for (x, y, d, col, pw) in ((140, 1285, 6.1, '#ffd9a0', 2.4), (325, 1215, 7.2, '#63ffb9', 2.2), (632, 1242, 7.1, '#ff5140', 2.6), (860, 1235, 6.2, '#5db4ff', 1.8), (735, 1290, 6.2, '#c79bff', 1.0)):
    l = bl.light('POINT', tuple(px(x, y, d)), None, pw, S.srgb(col), .12, name='glow')
T.beam(lamp, aim + (aim - lamp) * .42, .10, 1.28, T.beam_mat('beam', (1, .84, .60), .085, 2.0))
# dust in the beam
rng = np.random.default_rng(4); dm = M.emit('dust', (1, .85, .65), .9)
V, Q = [], []
cube = np.array([[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]]) * 1.0; tri = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]])
for i in range(90):
    f = rng.random() ** .8; r_ = .10 + 1.0 * f; a = rng.random() * 6.28; rr = r_ * np.sqrt(rng.random())
    pos = lamp + (aim - lamp) * f * 1.25 + np.array([rr * np.cos(a), rr * np.sin(a) * .6, rr * np.sin(a) * .5]); V.append(pos + cube * rng.uniform(.0012, .0034)); Q.append(tri + i * 6)
bl.make_mesh('dust', np.concatenate(V), np.concatenate(Q), dm, smooth=False)
cam = bl.camera(tuple(CAM), tuple(TGT), LENS, fstop=A['fstop'], focus=float(10.6))
for nm, p in (('man top', (-.26, 0, 3.4)), ('man feet', (-.26, 0, 0)), ('oath hand', (-1.3, -.35, 2.6)), ('mirror', (1.16, 1.7, 2.06)), ('sign', tuple(px(478, 1425, 5.0)))):
    bl.log('AT', nm, [round(v) for v in bl.project(cam, p, 1080, 1920)])
bd = tuple(float(v) for v in A['crop'].split(',')) if A['crop'] else None
bl.render(f"out/{A['name']}", A['w'], A['h'], A['spp'], border=bd)
