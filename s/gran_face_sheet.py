# The grandmother's face sheet: one expression per job, from the front and three-quarters (or from behind), in Frank's
# face-sheet light, in front of the same red velvet curtain. Her head is at Frank's size and place, so the sheets match.
#   e=<expression> views=front,34,back mask=hood|bandit banana=0|1 (the banana beside her, at the film's scale)
import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, bpy, math
from jl import bl, sdf as S, mats as M
from jl import skin as HP
from d1 import gran, gran_head as GH
A = bl.args(e='robber', views='front,34', w=520, h=580, spp=64, name='gfs', detail=1.0, fur=1.0, turn34=-32.0, mask='hood', banana=0, brows='arch', fins=1,
            wool='rasp')
GH.OPTS.update(brows=A['brows'], fins=bool(A['fins']), wool=A['wool'])
bl.reset(); R = math.radians
turn = bl.empty('turn')
neck = bl.empty('neck', (0, .03, 2.22), parent=turn)                  # she tilts her head from the base of her neck, like a puppet
neck.rotation_euler = [R(a) for a in GH.POSE.get(A['e'], (0, 0, 0))]
m = gran.materials()
root, hd = gran.head(GH.expr(A['e']), detail=A['detail'], fur=A['fur'], m=m, mask=A['mask'])
if A['banana']:                                                       # .60 long against her film head (scale .50); this head is at .56
    from d1 import props as PR
    ban = PR.banana(PR.materials()); ban.parent = turn; ban.location = (.74, -.44, 2.47); ban.scale = (.56 / gran.SCALE,) * 3
    ban.rotation_euler = (R(8), R(-35), R(-25))
root.parent = neck; root.location = (0, -.045, .57); root.scale = (.56,) * 3

# a placeholder for her mustard cardigan: shoulders and a ribbed neckband, so the head doesn't float
sh = S.union(S.ellip((0, .06, 1.78), (.58, .40, .44)), S.sphere((-.39, .07, 1.96), .19), S.sphere((.39, .07, 1.96), .19), k=.18)
sh = S.sub(sh, S.cone((0, .04, 2.01), (0, .04, 2.6), .215, .24), k=.04)
sh = S.union(sh, S.torus((0, .04, 2.195), .235, .054, squash=.9), k=.03)
sh = S.inter(sh, S.halfspace((0, 0, -1), -1.40))


def cuv(P, N):
    return np.stack([np.arctan2(P[:, 0], -(P[:, 1] - .04)) * .55 * 2.4, P[:, 2] * 2.4], 1)


def cpaint(P, N):
    c = np.tile(np.array(S.srgb('#c9962a')), (len(P), 1)) * (1 + .06 * S.fbm(P * 4, 2, 7)[:, None])
    h, row, col = GH.knit_cells(cuv(P, N))
    return np.clip(c * (.84 + .18 * h[:, None]), 0, 1)


def cdisp(P, N):
    h, row, col = GH.knit_cells(cuv(P, N))
    rib = np.exp(-((P[:, 2] - 2.195) / .06) ** 2)
    a = np.arctan2(P[:, 0], -(P[:, 1] - .04))
    return (.006 * (h - .4) * (1 - rib) + .007 * np.sin(a * 46) ** 2 * rib + .008 * S.fbm(P * 3, 2, 9)).astype(np.float32)
ob, V, Q, N, cols = bl.sculpt('cardigan', sh, (-.85, -.5, 1.38), (.85, .6, 2.31), .009, gran.knit_mat('g_cardi', GH.GAUGE), disp=cdisp, paint=cpaint, uv=cuv, keep=True)
ob.parent = turn
bl.fuzz('cardi_fz', V, Q, 12000, .020, .0007, m['fz'], cols, seed=5, lift=.5, curl=1.0, k=6, col_jitter=.08).parent = turn

bl.world((.06, .055, .075), .6)
bl.light('AREA', (-3.4, -5.0, 5.0), (0, 0, 2.6), 640, bl.kelvin(4500), 1.4)
bl.light('AREA', (3.6, 2.6, 4.4), (0, 0, 2.5), 460, bl.kelvin(7200), 1.2)
bl.light('AREA', (-3.4, 2.8, 2.9), (0, 0, 2.5), 210, (1, .38, .22), 1.0)
bl.light('AREA', (2.8, -5, 1.6), (0, 0, 2.4), 60, (1, .78, .55), 2.5)
V, Q = HP.curtain(y=4.4)
bl.make_mesh('curtain', V, Q, M.velvet('v', S.srgb('#3a0d12'), S.srgb('#a32a2a')))
for o in bpy.data.objects:                                              # the curtain stays out of her lenses: one soft highlight, no glare
    if o.type == 'MESH' and (o.name.startswith('curtain') or any(ms.material is not None and 'velvet' in ms.material.name for ms in o.material_slots)): o.visible_glossy = False
for v in A['views'].split(','):
    turn.rotation_euler = (0, 0, R({'front': 0.0, '34': A['turn34'], 'back': 145.0}[v]))
    for o in bpy.data.objects:                                         # magnifiers from the front, thin glass at three-quarters
        if o.name.startswith('g_lensM'): o.hide_render = v == '34'
        if o.name.startswith('g_lensT'): o.hide_render = v != '34'
    focus = (0, -.40, 2.85) if v != 'back' else (0, -.15, 3.05)
    if A['banana']: bl.camera((.26, -11, 2.84), (.26, 0, 2.78), 118, fstop=2.2, focus=focus)       # wider, to hold her and the banana
    else: bl.camera((0, -11, 2.92), (0, 0, 2.86), 158, fstop=1.6, focus=focus)
    bl.render(f"out/{A['name']}_{v}", A['w'], A['h'], A['spp'])
