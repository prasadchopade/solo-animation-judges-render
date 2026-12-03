# One hand of one Frank, upright on a short forearm: the hidden hand (its palm, its back), the oath, other poses.
import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, bpy, math
from mathutils import Matrix
from jl import bl, sdf as S, hand as H, mats as M
from jl.skin import ring_mesh, curtain
A = bl.args(d=1, pose='cross', cand='', az=180.0, w=480, h=560, spp=64, name='h3')
bl.reset(); D = A['d']; root = bl.empty('root'); POSE = A['pose']
if D == 1:
    from d1 import frank_body as FB
    from jl.skin import skin_paint, clay_disp
    m = FB.materials(); pose, st = FB.hand_for(POSE, A['cand'])
    hd = H.Hand(pose, st); o = bl.sculpt('hand', hd.f, (-1.40, -1.15, -1.10), (.98, 1.95, .60), .012, m['hskin'], disp=clay_disp, paint=skin_paint(hd)); o.parent = root
    for nf, zc in zip(hd.nails, hd.nail_c):
        q = bl.sculpt('nail', nf, np.array(zc) - .17, np.array(zc) + .17, .009, m['nail']); q.parent = root
    V, Q, uv = ring_mesh(.335, .35, -.60, -1.15, .035, 1.0); q = bl.make_mesh('cuff', V, Q, m['shirt'], uv=uv); q.parent = root
    V, Q, uv = ring_mesh(.42, .50, -.78, -2.6, .06, 2.2); q = bl.make_mesh('sleeve', V, Q, m['tweed'], uv=uv / 2.5 * 2.2); q.parent = root
    f = bl.fuzz('fz', V, Q, 9000, .07, .0022, m['fz'], np.tile(np.array(S.srgb('#6f8796')), (len(V), 1)), seed=4, lift=.5, curl=.9, col_jitter=.12); f.parent = root
    back, rim = ('#3a0d12', '#a32a2a'), ((1.0, .35, .25), bl.kelvin(7200))
elif D == 2:
    from d2 import toyman as TM
    m = TM.materials(); pose, st = TM.hand_for(POSE, A['cand'])
    hd = H.Hand(pose, st); o = bl.sculpt('hand', hd.f, (-1.3, -1.0, -1.0), (.95, 1.75, .55), .012, m['skin']); o.parent = root
    o = bl.lathe('cuff', [(.10, -1.02), (.335, -1.01), (.36, -.95), (.36, -.72), (.335, -.66), (.10, -.655)], m['white'], seg=80); o.rotation_euler = (math.radians(-90), 0, 0); o.parent = root
    o = bl.lathe('sleeve', [(.30, -2.6), (.40, -2.6), (.345, -1.02), (.10, -1.0)], m['suit'], seg=80); o.rotation_euler = (math.radians(-90), 0, 0); o.parent = root
    back, rim = ('#101018', '#2a2a3a'), ((1, .40, .36), bl.kelvin(7600))
else:
    from d3 import showman as SM, woodman as WM
    m = SM.materials(); pose, st = SM.hand_for(POSE, A['cand'])
    r, hd = WM.wood_hand(pose, m, 1.0, style=st); r.parent = root
    w = bl.sculpt('wristpeg', S.sub(S.cone((0, -.52, 0), (0, -.95, 0), .185, .205), S.sphere((0, -.40, 0), .172), k=.01), (-.35, -1.2, -.35), (.35, -.30, .35), .014, m['maple_h']); w.parent = root
    for pr, mt in (([(.001, -.60), (.18, -.58), (.30, -.50), (.36, -.50), (.345, -.66), (.33, -.86), (.10, -.88)][::-1], 'linen'), ([(.20, -2.6), (.42, -2.6), (.345, -1.5), (.32, -.84), (.10, -.82)], 'ivory')):
        o = bl.lathe('cuff', pr, m[mt], seg=72); o.rotation_euler = (math.radians(-90), 0, 0); o.parent = root
    back, rim = ('#06343a', '#2f9ea3'), ((1, .55, .28), bl.kelvin(7000))
root.matrix_world = Matrix.Translation((0, 0, -.25)) @ Matrix.Rotation(math.radians(A['az']), 4, 'Z') @ Matrix.Rotation(math.radians(90), 4, 'X') @ (Matrix.Diagonal((-1, 1, 1, 1)) if POSE == 'cross' else Matrix.Identity(4))
bl.world((.05, .045, .06), .6)
bl.light('AREA', (-2.6, -3.4, 3.2), (0, 0, .3), 280, bl.kelvin(4300), 1.1); bl.light('AREA', (3.0, 1.6, 2.0), (0, 0, .3), 230, rim[1], 1.0); bl.light('AREA', (-2.4, 2.2, .2), (0, 0, .3), 80, rim[0], .8)
V, Q = curtain(y=3.2); bl.make_mesh('curtain', V + [0, 0, -3], Q, M.velvet('v', S.srgb(back[0]), S.srgb(back[1])))
bl.camera((0, -6.6, .2), (0, 0, .08), 52, fstop=.9, focus=(0, -.2, .4))
bl.render(f"out/{A['name']}", A['w'], A['h'], A['spp'])
