# THE FRIDAY ROBBER: her keys' scenes and cameras (P3 animatic; P4/P5 reuse them). Each scene builds its set once and returns a dict
# with her (and his) builders, so a run can render several keys with her partly rebuilt between them (gran_body.build(reuse=...)).
# Cameras: CAMS[key] = (location, target, lens); a few are worked out from her pose (see the functions). World units: the stage's.
import math
import numpy as np, bpy
from mathutils import Matrix, Vector
from jl import bl, sdf as S, mats as M
from d1 import gran, gran_head as GH, gran_body as GB, gran_moves as MV, props as P, flats as F, theatre as T

R = math.radians
STEPS_AT = np.array([0.0, -.485, 0.0])                                 # the steps in front of the bank (props_sheet's bank_steps)
HER_DENT = np.array([.47, .245, .662])                                 # the bottom of her (small) dent, in the steps' own space; his is the big one
HIS_DENT = np.array([-.44, .30, .625])
CAMS = dict(
    SW=((.30, -4.40, 1.50), (.00, -.20, 1.15), 30.0),                  # the steps, wide, the bank behind (shots 5 and 20)
    S2=((.00, -2.90, 1.45), (.00, -.25, 1.15), 30.0),                  # the two-shot on the steps (shot 6)
    HC=((.62, -2.05, 1.62), (.38, -.40, 1.45), 50.0),                  # her close on the steps (shots 7 and 22)
    SL=((1.70, -2.70, 1.50), (-.35, -.35, .85), 32.0),                 # the steps three-quarter, her bending to his dent (shot 24)
    CU=((.20, -4.60, 1.15), (.00, -.60, .95), 45.0),                   # the curtsy, three-quarter, on the stage (shot 17)
    CI=((.55, .20, 2.90), (.55, .82, 1.40), 38.0),                     # the counter from above (shot 4), in frame 0's set
    MM=((2.60, -3.00, 1.50), (1.25, .85, 1.35), 55.0))                 # the stage mirror upstage right, her step and the two of them in it (shot 36)
MIRROR_AT = np.array([1.25, .85, 0.0])


def gc_camera(face, facing):
    """GC: her close at the bank, from the bank's side of frame 0: straight at her face, a little above it."""
    face = np.asarray(face, float); f = np.asarray(facing, float); f = f / np.linalg.norm(f)
    return tuple(face + f * 2.0 + np.array([0, 0, .12])), tuple(face + np.array([0, 0, -.06])), 55.0


def stage(cam, foot=8.0):
    m = T.build(T.materials(), tuple(cam), foot_power=foot, boards='calm', apron='plain')
    for o in bpy.data.objects:
        if o.name == 'fb' or o.name.startswith('fb.'): o.visible_camera = False; o.visible_glossy = False
        if o.type == 'MESH' and any(ms.material is not None and 'velvet' in ms.material.name for ms in o.material_slots): o.visible_glossy = False
    bl.world((.030, .030, .045), .40)
    return m


def lens_glass(objs):
    for o in objs:
        if o.name.startswith('g_lensM'): o.hide_render = True
        if o.name.startswith('g_lensT'): o.hide_render = False


def new_objects(fn):
    before = set(bpy.data.objects.keys()); r = fn(); return r, [o for o in bpy.data.objects if o.name not in before]


def warm_lights(subject, key=900.0, fill=60.0, rim=220.0, name='k'):
    s = np.asarray(subject, float)
    bl.light('SPOT', tuple(s + np.array([-1.6, -3.4, 2.4])), tuple(s), key, bl.kelvin(4100), .25, spot=18, blend=.6, name=name + '_key')
    bl.light('AREA', tuple(s + np.array([2.6, -3.0, .8])), tuple(s), fill, bl.kelvin(4600), 1.4, name=name + '_fill')
    r_ = bl.light('AREA', tuple(s + np.array([-1.4, 2.4, 2.2])), tuple(s), rim, (1, .55, .40), 1.0, name=name + '_rim'); r_.visible_glossy = False


# ---------------------------------------------------------------- frame 0's bank: GC and CI
def bank_set(hm, detail=.6, fur=.6):
    A = MV.FRAME0; CAM = np.array([A['cx'], A['cy'], A['cz']])
    m = stage(CAM, A['foot']); pm = P.materials(m)
    BL = np.array([A['bx'], A['by'], A['bz']]); bank, binfo = F.bank(pm, m, y=.30, bell_x=A['bell'], lamp=10.0); bank.location = tuple(BL)
    SILL, BELL = np.array(binfo['sill']) + BL, np.array(binfo['bell_top']) + BL
    P.teller(pm, 'up', tuple(SILL), tuple(BELL), hs=.37 * .75, fuzz=1500)
    sleeve = M.felt('t_sleeve', S.srgb('#1f2538'), scale=4, sheen=.3); cuff = M.plain('t_cuff', S.srgb('#f2eee6'), .55, sheen=.2)
    for left, fp, off, fd, bk, roll in P.TELLER['up']:
        Y = np.asarray(fd, float); Y /= np.linalg.norm(Y); hs = .37 * .75; pos = SILL + np.asarray(off, float); c0 = pos - Y * .93 * hs
        bl.tube_mesh('cuff_t', [c0 + Y * .01, c0 - Y * .055], .100, cuff, seg=24)
        bl.tube_mesh('sleeve_t', S.catmull([c0 - Y * .05, c0 - Y * .16, c0 + np.array([0, .20, -.22]), np.array([c0[0] * .9 + SILL[0] * .1, SILL[1] + .32, SILL[2] - .26])], 8), .093, sleeve, seg=24)
    return dict(m=m, pm=pm, sill=SILL, bell=BELL, counter_z=SILL[2], counter_front_y=SILL[1] - .725)


def her_giggle(hm, detail=.6, fur=.6, k=7, reuse=None):
    p = MV.giggle(k); A = MV.FRAME0
    (root, info), objs = new_objects(lambda: GB.build(p['E'], 'rob', m=hm, reuse=reuse, **MV.frame0_kwargs(p, detail, fur)))
    root.location = (A['hx'], A['hy'], 0); root.rotation_euler = (0, 0, R(A['yaw'])); bpy.context.view_layer.update(); lens_glass(bpy.data.objects)
    hw = np.array(info['head'].matrix_world.translation); yaw = R(A['yaw'] + p['headrot'][2])
    return root, info, hw, np.array([math.sin(yaw), -math.cos(yaw), 0.0])


def counter_insert(hm, pm, sill, counter_z, front_y, d=1 / .6):
    """CI: her hand on a small stack of banknotes at the counter's front edge, her sleeve coming over the edge; the banana lying on the
    counter beside it (P3's quick paper stack)."""
    made = []
    rng = np.random.default_rng(21); note = M.plain('ci_note', S.srgb('#6f9a6a'), .75, sheen=.2)
    c = np.array([sill[0] - .18, front_y + .26, counter_z])
    for i in range(7):
        o = bl.bevel_box('ci_note', (.26, .13, .005), note, .002, 1, loc=tuple(c + np.array([rng.normal() * .01, rng.normal() * .01, .003 + .0055 * i])), rot=(0, 0, rng.normal() * 6)); made.append(o)
    wr = c + np.array([-.02, -.10, .055]); Y = np.array([.15, 1.0, -.05]); Y /= np.linalg.norm(Y); Z = np.array([0, 0, 1.0]); Z = Z - (Z @ Y) * Y; Z /= np.linalg.norm(Z)
    X = np.cross(Y, Z); Rm = np.stack([X, Y, Z], 1)
    GB.put_hand('rest', Rm, wr, False, hm, lambda o: (made.append(o), o)[1], d, ring=('garnet', 'middle'))
    el = wr + np.array([-.06, -.30, -.10])
    sl = bl.sculpt('ci_sleeve', S.tube([tuple(el - np.array([.02, .08, .05])), tuple(el), tuple(wr - Y * .02)], [.080, .074, .064]), tuple(el - .25), tuple(wr + .15), .009 * d, hm['cardi'],
                   paint=lambda P_, N: np.tile(np.array(S.srgb('#c9962a')), (len(P_), 1)), uv=lambda P_, N: np.stack([P_[:, 0] * 9, P_[:, 1] * 9], 1)); made.append(sl)
    ban = P.banana(pm, 'ci_banana'); ban.scale = (MV.FRAME0['ban'],) * 3; ban.rotation_euler = (0, 0, R(28)); ban.location = (sill[0] + .30, front_y + .38, counter_z + .2)
    bpy.context.view_layer.update()
    zs = [(ob.matrix_world @ Vector(cn)).z for ob in [ban] + list(ban.children_recursive) if ob.type == 'MESH' for cn in ob.bound_box]
    if zs: ban.location.z += counter_z + .002 - min(zs)
    return made + [ban]


# ---------------------------------------------------------------- the steps, the bank behind: SW, S2, HC, SL
def steps_set():
    m = stage(CAMS['SW'][0]); pm = P.materials(m)
    bank, binfo = F.bank(pm, m, y=.30, bell_x=.28, lamp=6.0)
    st = F.steps(pm); st.location = tuple(STEPS_AT)
    return dict(m=m, pm=pm, steps=st)


def her_sit(hm, E, headrot, arms=None, reuse=None, detail=.6, fur=.6, bag=True):
    """Her in her dent (the small one), facing the street; her bag on the top step at her left; arms: overrides (e.g. the mug hand)."""
    dent = STEPS_AT + HER_DENT; loc = (dent[0], dent[1] - .035, dent[2] - .50)
    (root, info), objs = new_objects(lambda: GB.build(E, 'sit', mask='bandit', detail=detail, fur=fur, headrot=headrot, m=hm, reuse=reuse, arms=arms,
                                                      bag_sc=MV.FRAME0['bag'], mug_lean=MV.FRAME0['mug_lean'],
                                                      bag_at=(.62, .12, .75 - loc[2], 55.0) if bag else None))
    root.location = loc; root.rotation_euler = (0, 0, 0); bpy.context.view_layer.update(); lens_glass(bpy.data.objects)
    return root, info


def body_to_world(root, p):
    return np.array(root.matrix_world @ Vector([float(v) for v in p]))


def mug_at(pm, name, base_world, which='his', yaw=0.0, steam=0.0, scale=.95):
    kw = dict(P.HIS if which == 'his' else P.HERS); o = P.mug(pm, name, tea=True, steam_k=steam, seed=7 if which == 'his' else 8, **kw)
    o.location = tuple(float(v) for v in base_world); o.rotation_euler = (0, 0, R(yaw)); o.scale = (scale,) * 3; return o


def him_sit(pm, st, outfit='duty', mask=None, cap=True, E='halflaugh', steam=1.0, detail=.6, fur=.6):
    from d1 import officer as O, officer_head as OH
    root, info = O.sit(OH.expr(E), pose='sit_mug', outfit=outfit, cap=cap, mask=mask, steam_k=steam, pm=pm, detail=detail, fur=fur)
    root.parent = st; bpy.context.view_layer.update(); return root, info


def bend_arm(target_body, lean, sh=(-.290, .045, 1.005)):
    """Her right arm reaching to a point (her body's frame) while she bends forward by lean degrees at the hips: the arm's points are
    given before the bend (gran_body builds them in the upper body's frame), so undo the bend on the target, then solve the arm."""
    piv = np.array([0, .03, .62]); a = R(lean)                           # up.rotation = -lean about x; lean < 0 bends her forward
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    p = piv + Rx @ (np.asarray(target_body, float) - piv)
    el, wr = MV.ik(np.array(sh), p, np.array([-.6, .3, -.6]), .27, .30)
    return tuple(el), tuple(wr)
