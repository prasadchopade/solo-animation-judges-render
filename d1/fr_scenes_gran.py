# THE FRIDAY ROBBER: her keys' scenes and cameras (P3 animatic; P4/P5 reuse them). Four sets, each built once per run: frame 0's bank
# (GC, CI), the steps in front of the bank (SW_a, SW_b, HC_a, HC_b, S2, SL), the bare stage (CU) and her front door (MM). A key is a
# function that poses her (gran_body.build, reusing what the last key built), adds its props, lights and camera, and returns what the
# safe-zone check should look at. World units: the stage's; her body's frame: x her left, -y her front, z up.
import math
import numpy as np, bpy
from mathutils import Matrix, Vector
from jl import bl, sdf as S, mats as M
from d1 import gran_head as GH, gran_body as GB, gran_moves as MV, props as P, flats as F, theatre as T

R = math.radians
STEPS_AT = np.array([0.0, -.485, 0.0])                                 # the steps in front of the bank (props_sheet's bank_steps); bank face y .30
HER_DENT = np.array([.47, .245, .662])                                 # the bottom of her (small) dent, in the steps' own space
HIS_DENT = np.array([-.44, .30, .625])                                 # his (the big one): officer.DENT
SIT_LOC = tuple(STEPS_AT + HER_DENT + np.array([0, -.035, -.50]))      # her root when she sits in her dent (her seat is .50 above her root)
MUG_HIS, MUG_HERS = (.88, -.54, .50), (1.15, -.53, .50)                # the two mugs on the middle step at her left (full size: props.HIS/HERS)
BAG_ON_STEP = (.60, .14, .75 - SIT_LOC[2], 55.0)                       # her bag on the top step at her left (her root's frame), turned
DOOR_Y = .40; DOOR_DENT = np.array([-.40, .10, .19])                   # her front door's face; where his dent's bottom goes on her doorstep
MIRROR_AT = np.array([1.30, .22, 0.0])                                 # the stage mirror, upstage right of her door

# cameras: key -> (location, target, lens). Her head is big (about .7 wide): closes need 2.7+ units at 40-45 mm. Keep
# clear of the reel columns at x +-1.90, y -1.35 (r .29) and the wing curtains (x beyond +-2.0, y -.35). GC's is worked out from her face (gc_camera); the rest are fixed.
CAMS = dict(
    CI=((.47, .43, 2.62), (.52, .88, 1.40), 40.0),                    # the counter from above, her side at the bottom of the picture
    SW=((.55, -4.40, 1.45), (.30, -.25, 1.10), 30.0),                 # the steps wide, the bank behind (shots 5 and 20)
    S2=((.10, -3.10, 1.50), (.00, -.30, 1.15), 24.0),                 # the two of them on the steps (shot 6)
    HC=((.95, -3.40, 1.65), (.25, -.40, 1.30), 40.0),                 # her close on the steps (shots 7 and 22)
    SL=((1.25, -1.05, 1.25), (-.45, -.45, .70), 30.0),                 # the steps from the side, three-quarter: she bends to his dent (shot 24)
    CU=((.15, -4.60, 1.10), (.00, -.80, .98), 52.0),                  # the curtsy, three-quarter, the bent knee to us (shot 17)
    MM=((1.00, -3.20, 1.30), (1.30, .22, 1.05), 58.0))                # the stage mirror: two backs on her doorstep in it (shot 36)


def gc_camera(face):
    """GC: her close at the bank from the teller's side (screen right, the bank's side), level with her eyes, three-quarter."""
    face = np.asarray(face, float); d = np.array([.95, -.32, 0.0]); d /= np.linalg.norm(d)
    return tuple(face + d * 2.70 + np.array([0, 0, .06])), tuple(face + np.array([-.02, 0, -.22])), 42.0


# ---------------------------------------------------------------- shared pieces
def stage(cam, foot=8.0):
    m = T.build(T.materials(), tuple(cam), foot_power=foot, boards='calm', apron='plain')     # the film's one floor
    for o in bpy.data.objects:
        if o.name == 'fb' or o.name.startswith('fb.'): o.visible_camera = False; o.visible_glossy = False
        if o.name.startswith(('swag', 'fringe', 'braid')): o.hide_render = True
        if o.type == 'MESH' and any(ms.material is not None and 'velvet' in ms.material.name for ms in o.material_slots): o.visible_glossy = False
    bl.world((.030, .030, .045), .40)
    return m


def lens_glass():
    for o in bpy.data.objects:
        if o.name.startswith('g_lensM'): o.hide_render = True
        if o.name.startswith('g_lensT'): o.hide_render = False


def clear(prefixes):
    for o in list(bpy.data.objects):
        if o.name.startswith(prefixes): bpy.data.objects.remove(o, do_unlink=True)


def lights(face, extra=(), follow=None, warm=1.0):
    """The key's light: a warm key on her face, the follow spot from the front of house, a cool rim and a red one from behind, a soft
    fill. extra: (kind, loc, target, power, colour, size) more. Removes the last key's lights first."""
    clear(('kl_',)); f = np.asarray(face, float)
    bl.light('SPOT', tuple(f + np.array([-1.5, -3.6, 1.9])), tuple(f), 1100 * warm, bl.kelvin(4100), .14, spot=12, blend=.55, name='kl_face')
    fo = np.asarray(follow if follow is not None else f - np.array([0, 0, .7]), float)
    bl.light('SPOT', tuple(fo + np.array([-1.6, -8.8, 5.2])), tuple(fo), 4200, bl.kelvin(4300), .16, spot=17, blend=.35, name='kl_follow')
    bl.light('AREA', tuple(f + np.array([-2.6, -1.0, .6])), tuple(f), 60, bl.kelvin(4200), 1.2, name='kl_fill')
    bl.light('AREA', tuple(f + np.array([2.0, 3.0, 2.6])), tuple(f), 170, bl.kelvin(4600), 1.0, name='kl_rimc')
    r_ = bl.light('AREA', tuple(f + np.array([-2.2, 3.0, 1.3])), tuple(f), 130, (1, .36, .22), .9, name='kl_rimr'); r_.visible_glossy = False
    for i, (kind, loc, tgt, pw, col, size) in enumerate(extra):
        bl.light(kind, tuple(loc), tuple(tgt), pw, col, size, name=f'kl_x{i}')


def camera(loc, target, lens, focus=None, fstop=None):
    clear(('cam',)); return bl.camera(tuple(float(v) for v in loc), tuple(float(v) for v in target), lens, fstop=fstop, focus=focus)


def mug(pm, name, at, which='his', yaw=0.0, steam=0.0, scale=1.0, tea=True):
    """One of the pair, standing at a point (world), full size (props.HIS: his; HERS: hers, chipped and dented)."""
    kw = dict(P.HIS if which == 'his' else P.HERS); o = P.mug(pm, name, tea=tea, steam_k=steam, seed=7 if which == 'his' else 8, lean=(-.03, .05), **kw)
    o.location = tuple(float(v) for v in at); o.rotation_euler = (0, 0, R(yaw)); o.scale = (scale,) * 3; return o


def face_of(info, fallback):
    try:
        v = np.array(info['head'].matrix_world.translation, float)
        if v.shape == (3,): return v
    except Exception:
        pass
    return np.asarray(fallback, float)


def body_point(root_loc, yaw, p):
    """A point in her body's frame -> world (her root at root_loc, turned yaw degrees about z)."""
    c, s = math.cos(R(yaw)), math.sin(R(yaw)); x, y, z = p
    return np.array([root_loc[0] + c * x - s * y, root_loc[1] + s * x + c * y, root_loc[2] + z])


def world_to_body(root_loc, yaw, p):
    c, s = math.cos(R(yaw)), math.sin(R(yaw)); d = np.asarray(p, float) - np.asarray(root_loc, float)
    return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], d[2]])


def bent_arm(side, wrist, lean, pole=(-.6, .3, -.6), fy=(0, 0, -1), fc=(1, 0, 0), hand='rest'):
    """An arm whose wrist goes to a point (her body's frame, after she bends forward by -lean degrees at the hips): solved in the bent
    frame, then given back unbent (gran_body builds the arms in the upper body's frame, then turns it). Returns build's arm tuple."""
    piv = np.array([0, .03, .62]); a = R(-lean)
    U = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])      # up.rotation_euler = (R(-lean), 0, 0)
    sh = np.array([.290 * (1 if side == 'l' else -1), .045, 1.005]); sh_b = piv + U @ (sh - piv)
    el_b, wr_b = MV.ik(sh_b, np.asarray(wrist, float), MV.unit(pole), MV.L1, MV.L2)
    back = lambda p: tuple(piv + U.T @ (np.asarray(p) - piv))
    return (back(el_b), back(wr_b), hand, tuple(U.T @ MV.unit(fy)), tuple(U.T @ MV.unit(fc)))


def her(hm, E, pose, loc, yaw, A, reuse=None, mask='bandit', **kw):
    root, info = GB.build(E, pose, mask=mask, detail=A['detail'], fur=A['fur'], m=hm, reuse=reuse, bag_sc=MV.FRAME0['bag'], mug_lean=MV.FRAME0['mug_lean'], **kw)
    root.location = tuple(float(v) for v in loc); root.rotation_euler = (0, 0, R(yaw)); bpy.context.view_layer.update(); lens_glass()
    return root, info


def hide_her(root, hide=True):
    for o in [root] + list(root.children_recursive): o.hide_render = hide


# ---------------------------------------------------------------- frame 0's bank: GC, CI
def bank_set(A, fuzz=1500):
    F0 = MV.FRAME0; cam0 = np.array([F0['cx'], F0['cy'], F0['cz']])
    m = stage(cam0, F0['foot']); pm = P.materials(m); hm = GB.materials()
    BL = np.array([F0['bx'], F0['by'], F0['bz']]); bank, binfo = F.bank(pm, m, y=.30, bell_x=F0['bell'], lamp=10.0); bank.location = tuple(BL)
    sill, bell = np.array(binfo['sill']) + BL, np.array(binfo['bell_top']) + BL
    hs = .37 * .75; P.teller(pm, 'up', tuple(sill), tuple(bell), hs=hs, fuzz=fuzz)
    sleeve = M.felt('t_sleeve', S.srgb('#1f2538'), scale=4, sheen=.3); cuff = M.plain('t_cuff', S.srgb('#f2eee6'), .55, sheen=.2)
    for left, fp, off, fd, bk, roll in P.TELLER['up']:
        Y = np.asarray(fd, float); Y /= np.linalg.norm(Y); c0 = sill + np.asarray(off, float) - Y * .93 * hs
        bl.tube_mesh('cuff_t', [c0 + Y * .01, c0 - Y * .055], .100, cuff, seg=24)
        bl.tube_mesh('sleeve_t', S.catmull([c0 - Y * .05, c0 - Y * .16, c0 + np.array([0, .20, -.22]), np.array([c0[0] * .9 + sill[0] * .1, sill[1] + .32, sill[2] - .26])], 8), .093, sleeve, seg=24)
    return dict(m=m, pm=pm, hm=hm, sill=sill, top=float(sill[2]), front=float(sill[1] - .725), her=None)


def key_GC(st, A):
    """Shot 2: her close from the teller's side, the giggle behind her hand (P2's k7)."""
    p = MV.giggle(7); F0 = MV.FRAME0
    root, info = GB.build(p['E'], 'rob', m=st['hm'], reuse=st['her'], **MV.frame0_kwargs(p, A['detail'], A['fur']))
    root.location = (F0['hx'], F0['hy'], 0); root.rotation_euler = (0, 0, R(F0['yaw'])); bpy.context.view_layer.update(); lens_glass(); st['her'] = info; st['root'] = root
    face = face_of(info, (-.33, -1.12, 1.62)); loc, tgt, lens = gc_camera(face)
    lights(face, follow=face - np.array([0, 0, .5]), extra=[('SPOT', face + np.array([2.2, -.9, .6]), face, 380, bl.kelvin(4400), .3)])
    cam = camera(loc, tgt, lens, focus=tuple(face), fstop=4.0)
    return cam, dict(face=('g_head', 'g_mask', 'g_bun', 'g_hair'), hand=('g_hand',), banana=('gran_banana',))


def key_CI(st, A):
    """Shot 4: the counter from above: her hand on a small stack of banknotes, pushing it back to the teller; the banana lying on the
    counter. (P3's quick paper stack.) Her body is hidden: only this hand and its sleeve, coming over the counter's edge."""
    if st.get('root') is not None: hide_her(st['root'])
    hm, pm, top, front, sill = st['hm'], st['pm'], st['top'], st['front'], st['sill']; clear(('ci_',))
    note = M.plain('ci_note_m', S.srgb('#6f9a6a'), .75, sheen=.2); band = M.plain('ci_band_m', S.srgb('#e9e0c8'), .6)
    c = np.array([sill[0] - .10, front + .30, top]); rng = np.random.default_rng(21)
    for i in range(9):
        bl.bevel_box('ci_note', (.30, .15, .0045), note, .0015, 1, loc=tuple(c + np.array([rng.normal() * .006, rng.normal() * .006, .0025 + .005 * i])), rot=(0, 0, rng.normal() * 4))
    bl.bevel_box('ci_band', (.045, .152, .049), band, .002, 1, loc=tuple(c + np.array([.07, 0, .0245])))
    Y = MV.unit([.10, 1.0, -.10]); Z = np.array([0, 0, 1.0]); Z = MV.unit(Z - (Z @ Y) * Y); X = np.cross(Y, Z); Rm = np.stack([X, Y, Z], 1)
    wr = c + np.array([-.02, -.17, .058]); made = []
    GB.put_hand('rest', Rm, wr, False, hm, lambda o: (made.append(o), o)[1], 1 / A['detail'], ring=('garnet', 'middle'))
    for o in made: o.name = 'ci_hand'
    el = wr + np.array([-.05, -.31, -.02]); sh = el + np.array([-.04, -.25, -.12])
    must = np.array(S.srgb('#c9962a'))
    bl.sculpt('ci_sleeve', S.tube([tuple(sh), tuple(el), tuple(wr - Y * .025)], [.086, .080, .066]), tuple(np.minimum(sh, wr) - .15), tuple(np.maximum(sh, wr) + .15), .008 / A['detail'], hm['cardi'],
              paint=lambda P_, N: np.tile(must, (len(P_), 1)), uv=lambda P_, N: np.stack([P_[:, 0] * 9, P_[:, 1] * 9], 1))
    ban = P.banana(pm, 'ci_banana'); ban.scale = (MV.FRAME0['ban'],) * 3; ban.rotation_euler = (0, 0, R(14)); ban.location = (c[0] + .20, c[1] + .42, top + .2)
    bpy.context.view_layer.update()
    zs = [(o.matrix_world @ Vector(cn)).z for o in [ban] + list(ban.children_recursive) if o.type == 'MESH' for cn in o.bound_box]
    if zs: ban.location.z += top + .001 - min(zs)
    lights(c + np.array([0, 0, .4]), follow=c, warm=.6, extra=[('AREA', c + np.array([-.6, -.9, 1.6]), c, 90, bl.kelvin(4300), 1.0)])
    loc, tgt, lens = CAMS['CI']; cam = camera(loc, tgt, lens)
    return cam, dict(hand=('ci_hand', 'ci_sleeve'), notes=('ci_note', 'ci_band'), banana=('ci_banana',))


# ---------------------------------------------------------------- the steps, the bank behind: SW_a, SW_b, HC_a, HC_b, S2, SL
def steps_set(A):
    m = stage(CAMS['SW'][0]); pm = P.materials(m); hm = GB.materials()
    F.bank(pm, m, y=.30, bell_x=.28, lamp=6.0)
    stp = F.steps(pm); stp.location = tuple(STEPS_AT)
    return dict(m=m, pm=pm, hm=hm, steps=stp, her=None)


def sit_her(st, A, E, headrot, arms=None, bag=True):
    root, info = her(st['hm'], E, 'sit', SIT_LOC, 0.0, A, reuse=st['her'], headrot=headrot, arms=arms, bag_at=BAG_ON_STEP if bag else None)
    st['her'] = info
    for o in bpy.data.objects:                                          # the mugs are out of the bag, on the step
        if o.name.startswith('gran_bag_mug'): o.hide_render = True
    return root, info


def two_mugs(st, his=True, steam_his=.6, steam_hers=.9):
    clear(('k_mug',))
    if his: mug(st['pm'], 'k_mug_his', MUG_HIS, 'his', yaw=-150, steam=steam_his)
    mug(st['pm'], 'k_mug_hers', MUG_HERS, 'hers', yaw=-30, steam=steam_hers)


def key_SW_a(st, A):
    """Shot 5: the steps wide; she sits in her dent, the bag and both mugs beside her, his dent empty."""
    root, info = sit_her(st, A, GH.expr('wait', gaze=(0.0, -.04)), (-6, 3, 8)); two_mugs(st)
    face = face_of(info, (.47, -.32, 1.66)); lights(face, follow=np.array([0, -.3, .9]), warm=.8)
    cam = camera(*CAMS['SW']); return cam, dict(face=('g_head', 'g_mask', 'g_bun'), bag=('gran_bag',), mugs=('k_mug',), dent=None)


def key_SW_b(st, A):
    """Shot 20: the same camera; she looks at his empty dent."""
    root, info = sit_her(st, A, GH.expr('wait', gaze=(-.20, -.22)), (12, 0, -50)); two_mugs(st, steam_his=.3)
    face = face_of(info, (.47, -.32, 1.66)); lights(face, follow=np.array([0, -.3, .9]), warm=.8)
    cam = camera(*CAMS['SW']); return cam, dict(face=('g_head', 'g_mask', 'g_bun'), bag=('gran_bag',), mugs=('k_mug',))


HAND_OUT = (-.50, -.36, .96)                                            # HC_a: her right hand out toward him, palm up, his mug on it


def key_HC_a(st, A):
    """Shot 7: her close; she hands him his mug ("That's the trouble, dear.")."""
    sh = np.array([-.29, .045, 1.005]); el, wr = MV.ik(sh, np.array(HAND_OUT), MV.unit([-.3, .4, -1.0]), MV.L1, MV.L2)
    arms = {'r': (tuple(el), tuple(wr), 'open', (-.55, -.80, .05), (0, 0, 1))}
    root, info = sit_her(st, A, GH.expr('tease', open=.22, gaze=(-.18, -.05)), (-4, 3, -28), arms=arms); two_mugs(st, his=False)
    Y = MV.unit([-.55, -.80, .05]); pc = body_point(SIT_LOC, 0, np.array(wr) + Y * .085) + np.array([0, 0, .030])
    clear(('k_mug_his',)); mug(st['pm'], 'k_mug_his', pc, 'his', yaw=-60, steam=1.0)
    face = face_of(info, (.47, -.32, 1.66)); lights(face, follow=face - np.array([.2, 0, .5]))
    cam = camera(*CAMS['HC'], focus=tuple(face), fstop=4.5); return cam, dict(face=('g_head', 'g_mask', 'g_bun'), hand=('g_hand',), mug=('k_mug_his',))


def key_HC_b(st, A):
    """Shot 22: the same camera; lips pressed, looking at his mug on the step: the empty Friday face, dry-eyed."""
    root, info = sit_her(st, A, GH.expr('empty', gaze=(.12, -.30)), (16, -3, 30)); two_mugs(st, steam_his=0.0, steam_hers=.7)
    face = face_of(info, (.47, -.32, 1.66)); lights(face, follow=face - np.array([.2, 0, .5]))
    cam = camera(*CAMS['HC'], focus=tuple(face), fstop=4.5); return cam, dict(face=('g_head', 'g_mask', 'g_bun'), mugs=('k_mug',))


def key_S2(st, A):
    """Shot 6: the two-shot: him in his dent (officer.sit, read-only), her in hers, her mug on the step."""
    from d1 import officer as O, officer_head as OH
    root, info = sit_her(st, A, GH.expr('tease', gaze=(-.30, -.02)), (-4, 3, -32)); two_mugs(st, his=False)
    clear(('officer_sit', 'o_')); hr, hi = O.sit(OH.expr('halflaugh'), pose='sit_mug', outfit='duty', cap=True, steam_k=1.0, pm=st['pm'], detail=A['detail'], fur=A['fur'])
    hr.parent = st['steps']; bpy.context.view_layer.update()
    face = face_of(info, (.47, -.32, 1.66)); lights((face + np.array([-.45, 0, 0])), follow=np.array([0, -.3, .9]))
    cam = camera(*CAMS['S2']); return cam, dict(her=('g_head', 'g_mask', 'g_bun'), him=('o_',), mugs=('k_mug', 'o_sitmug'))


SL_LOC, SL_YAW, SL_LEAN = (-.66, -.84, .25), 180.0, -45.0              # on the bottom step, facing the steps, his dent in front of her


def key_SL(st, A):
    """Shot 24: she bends to set his full mug in his dent (her right hand round it), then goes."""
    clear(('officer_sit', 'o_', 'k_mug'))
    dent = STEPS_AT + HIS_DENT; mc = dent + np.array([.02, 0, .15])     # the mug's middle, standing in the dent (full, cold)
    wr = world_to_body(SL_LOC, SL_YAW, mc + np.array([.14, -.04, .02]))  # her hand round its side (her right is the world's +x here)
    r = bent_arm('r', wr, SL_LEAN, pole=(-.8, .3, -.5), fy=(.2, -.8, -.5), fc=(1, 0, 0), hand='hold')
    shl = np.array([.29, .045, 1.005]); piv = np.array([0, .03, .62]); a = R(-SL_LEAN)
    U = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]]); shl_b = piv + U @ (shl - piv)
    l = bent_arm('l', shl_b + np.array([.05, -.10, -.50]), SL_LEAN, pole=(.6, .3, -.4), fy=(0, -.2, -1), fc=(-1, .15, 0), hand='rest')   # the other arm hangs
    root, info = her(st['hm'], GH.expr('wait', gaze=(0.0, -.35)), 'stand', SL_LOC, SL_YAW, A, reuse=st['her'], headrot=(18, 0, 0),
                     arms={'r': r, 'l': l, 'lean': SL_LEAN, 'bag': None})
    st['her'] = info
    mug(st['pm'], 'k_mug_his', dent + np.array([.02, 0, 0]), 'his', yaw=-100, steam=0.0)
    face = face_of(info, body_point(SL_LOC, SL_YAW, (0, -.5, 1.3))); lights(face, follow=mc, extra=[('SPOT', mc + np.array([.8, -1.4, 1.6]), mc, 300, bl.kelvin(4300), .2)])
    cam = camera(*CAMS['SL']); return cam, dict(face=('g_head', 'g_mask', 'g_bun'), hand=('g_hand',), mug=('k_mug_his',))


# ---------------------------------------------------------------- the stage: CU
def stage_set(A):
    m = stage(CAMS['CU'][0]); pm = P.materials(m); return dict(m=m, pm=pm, hm=GB.materials(), her=None)


CU_LOC, CU_YAW = (0.0, -.80, 0.0), 35.0                                  # three-quarter: her right side (the bent knee, the leg behind) to us


def key_CU(st, A):
    """Shot 17: the curtsy, three-quarter so the bent knee shows; her face to the camera."""
    hr = np.array(GH.POSE['curtsy'], float) + [0, 0, -CU_YAW]
    root, info = her(st['hm'], GH.expr('tease'), 'curtsy', CU_LOC, CU_YAW, A, reuse=st['her'], headrot=tuple(hr)); st['her'] = info
    face = face_of(info, (0, -.85, 1.45)); lights(face, follow=np.array([0, -.8, .8]))
    cam = camera(*CAMS['CU']); return cam, dict(face=('g_head', 'g_mask', 'g_bun'), knee=('g_leg', 'g_skirt', 'g_shoe'))


# ---------------------------------------------------------------- her front door, the stage mirror: MM
def door_set(A):
    m = stage(CAMS['MM'][0]); pm = P.materials(m); F.front_door(pm, m, y=DOOR_Y)
    T.cheval(m, MIRROR_AT, np.array(CAMS['MM'][0]), np.array([0, .05, .80]), w=1.06, z0=.18, z1=3.0, power=0, bulb_gap=.32, bevel=.045, spots=True, glare=.03)
    return dict(m=m, pm=pm, hm=GB.materials(), her=None)


def key_MM(st, A):
    """Shot 36, the last picture: the mirror shows the two of them from behind on her doorstep, a mug each, steam between them. At her own
    door she wears no mask (HQ): mask='none'."""
    from d1 import officer as O, officer_head as OH
    seat = np.array([.40, .10, .19]); loc = seat + np.array([0, -.035, -.50])
    root, info = her(st['hm'], GH.expr('moved'), 'sit', loc, 0.0, A, reuse=st['her'], mask='none', headrot=(-4, 0, -14), arms=dict(feet_z=-loc[2])); st['her'] = info
    sp = bl.empty('door_dents', tuple(DOOR_DENT - np.array(HIS_DENT)))    # his dent's frame, moved onto her doorstep
    hr, hi = O.sit(OH.expr('halflaugh'), pose='sit_mug', outfit='off', cap=False, mask=True, steam_k=1.0, pm=st['pm'], detail=A['detail'], fur=A['fur'])
    hr.parent = sp; bpy.context.view_layer.update()
    mug(st['pm'], 'k_mug_hers', (.02, .16, .19), 'hers', yaw=-60, steam=1.0)
    face = face_of(info, (.40, .06, 1.17)); c = np.array([0, .1, .9])
    lights(c + np.array([0, 0, .3]), follow=c, extra=[('AREA', MIRROR_AT + np.array([-.6, -1.6, 1.8]), MIRROR_AT + np.array([0, 0, 1.0]), 120, bl.kelvin(4300), 1.0)])
    cam = camera(*CAMS['MM']); return cam, dict(mirror=('cheval', 'cglass'), her=('g_head', 'g_mask', 'g_bun'), him=('o_',), mug=('k_mug',))


def key_NM(st, A):
    """A check, not a shot: her face with mask='none' (at her door), close and from the front, after MM (same set)."""
    seat = np.array([.40, .10, .19]); loc = seat + np.array([0, -.035, -.50])
    root, info = her(st['hm'], GH.expr('neutral'), 'sit', loc, 0.0, A, reuse=st['her'], mask='none', headrot=(-4, 2, 8), arms=dict(feet_z=-loc[2])); st['her'] = info
    face = face_of(info, (.40, .06, 1.17)); lights(face)
    cam = camera(face + np.array([.10, -1.55, .05]), face + np.array([0, 0, -.02]), 50.0); return cam, dict(face=('g_head', 'g_hair', 'g_bun', 'g_rim'))


SETS = dict(bank=(bank_set, ['GC', 'CI']), steps=(steps_set, ['SW_a', 'SW_b', 'HC_a', 'HC_b', 'S2', 'SL']), stage=(stage_set, ['CU']), door=(door_set, ['MM', 'NM']))
KEYS = dict(GC=key_GC, CI=key_CI, SW_a=key_SW_a, SW_b=key_SW_b, HC_a=key_HC_a, HC_b=key_HC_b, S2=key_S2, SL=key_SL, CU=key_CU, MM=key_MM, NM=key_NM)
