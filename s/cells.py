# One cell of a character sheet. d = direction (1, 2, 3); what = judge | man | face
import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, bpy, math
from jl import bl, sdf as S, mats as M
from jl import skin as HP
A = bl.args(d=1, what='judge', who='clause', e='polite', e2='', az=0.0, w=420, h=520, spp=64, name='cell', detail=.9, sil=0)
bl.reset(); D = A['d']; far = A['what'] != 'judge'
if D == 1:
    from d1 import judges as J, frank_head as FH, frank_body as FB
    V, Q = HP.curtain(y=4.4 if far else 2.6, w=8 if far else 5, z0=-.2 if far else -2, z1=7 if far else 4, folds=3.1 if far else 5, amp=.28 if far else .14); bl.make_mesh('curtain', V, Q, M.velvet('v', S.srgb('#3a0d12'), S.srgb('#a32a2a'), 1 if far else 2)); rim = ((1, .38, .22), bl.kelvin(7200)); fl = M.wood('fl', scale=.8 if far else 1.6, axis='X')
elif D == 2:
    from d2 import judges as J, toyman as TM
    bl.bevel_box('wall', (30, .2, 20), M.plain('wl', (.012, .012, .022), .6), 0, 1, loc=(0, 5 if far else 3, 4)); rim = ((1, .28, .16), (.35, .55, 1)); fl = M.glossblack('gf', (.004, .004, .007), .08)
else:
    from d3 import tellies as J, showman as SM
    V, Q = HP.curtain(y=4.4 if far else 2.6, w=8 if far else 5, z0=-.2 if far else -2, z1=7 if far else 4, folds=3.1 if far else 5, amp=.28 if far else .14); bl.make_mesh('curtain', V, Q, M.velvet('v', S.srgb('#06343a') if far else S.srgb('#4a1c0c'), S.srgb('#2f9ea3') if far else S.srgb('#c9702c'), 1 if far else 2)); rim = ((1, .55, .25), bl.kelvin(7000)); fl = M.wood('fl', S.srgb('#5a2f14'), S.srgb('#c58a50'), .8 if far else 1.6, 'X')
R = math.radians
if A['what'] == 'judge':
    m = J.mats(); w = A['who']; e, e2 = A['e'], A['e2']; st = 2.4
    if D == 1:
        if w == 'gemmini': r, (a, b) = J.gemmini(m, e, e2, strength=st)
        else: r, h = getattr(J, w)(m, e, strength=st)
    elif D == 2:
        if w == 'gemmini': r, (a, b) = J.gemmini(m, e, e2, strength=st)
        else: r, h = getattr(J, w)(m, e, strength=st)
    else:
        r = J.gemmini(m, e, e2, strength=st)[0] if w == 'gemmini' else getattr(J, w)(m, e, strength=st)
    r.rotation_euler = (0, 0, R(A['az'])); fz = {1: -1.19, 2: -1.24, 3: dict(clause=-.505, chatty=-.66, grock=-.30, gemmini=-.80)[w]}[D]
    bl.bevel_box('table', (8, 8, .1), fl, .02, loc=(0, 0, fz - .05))
    bl.world((.06, .055, .075), .7); bl.light('AREA', (-2.0, -3.0, 2.6), (0, 0, -.2), 190, bl.kelvin(4200), .8); bl.light('AREA', (2.2, 1.6, 1.4), (0, 0, -.2), 95, rim[1], .8); bl.light('AREA', (-2.2, 1.8, .6), (0, 0, -.3), 60, rim[0], .7)
    bl.camera((0, -6.2, .15), (0, 0, -.40 if D != 3 else -.10), 92 if D != 3 else 108, fstop=2.6, focus=(0, -.2, 0))
else:
    if D == 1:
        POSE = dict(smug=(-9, -2, 4), beam=(-4, 5, 8), outrage=(7, 3, -5), caught=(5, -4, 8), laugh=(-17, 5, -8), touched=(9, 8, 12), oath=(-6, 1, 5)); root, info = FB.build(FH.expr(A['e']), pose='oath' if A['what'] == 'man' else 'behind', detail=A['detail'], fur=1.0, headrot=POSE.get(A['e'], (-6, 1, 5))); zc, zt = 1.70, 2.66
    elif D == 2:
        root, info = TM.build(A['e'], detail=A['detail']); zc, zt = 1.68, 2.72
    else:
        root, info = SM.build(A['e'], detail=A['detail']); zc, zt = 1.76, 2.95
    root.rotation_euler = (0, 0, R(A['az'])); bl.bevel_box('floor', (14, 14, .2), fl, .02, loc=(0, -2, -.1)); bl.world((.06, .055, .075), .6)
    z = zt if A['what'] == 'face' else zc
    bl.light('AREA', (-3.4, -5.0, 5.0), (0, 0, z), 640, bl.kelvin(4500), 1.4); bl.light('AREA', (3.6, 2.6, 4.4), (0, 0, z), 460, rim[1], 1.2); bl.light('AREA', (-3.4, 2.8, 2.9), (0, 0, z), 230, rim[0], 1.0); bl.light('AREA', (2.8, -5, 1.6), (0, 0, z), 60, (1, .78, .55), 2.5)
    if A['what'] == 'face': bl.camera((0, -11, zt + .04), (0, 0, zt), 118 if D != 2 else 104, fstop=1.6, focus=(0, -.45, zt + .2))
    else: bl.camera((0, -13, 2.1), (0, 0, zc + .02), 88, fstop=2.4, focus=(0, -.4, 1.9))
if A['sil']:
    for o in list(bpy.data.objects):
        if o.name.startswith(('curtain', 'wall', 'floor', 'table')): bpy.data.objects.remove(o, do_unlink=True)
    bpy.context.scene.camera.data.dof.use_dof = False
    bl.render(f"out/{A['name']}", A['w'], A['h'], 8, transparent=True, denoise=False)
else:
    bl.render(f"out/{A['name']}", A['w'], A['h'], A['spp'])
