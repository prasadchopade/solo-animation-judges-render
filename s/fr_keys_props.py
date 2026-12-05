# THE FRIDAY ROBBER, P3: the props builder's keys for the animatic, and their cameras, kept here for P4 and P5.
#   what = a comma list of scenes, each built once for its keys:
#     bank    TG   the teller's window: the sleeved gloves delighted, one ringing the bell (shot 3)
#             TG2  the same window: the banana's tip in, the glove stopped short above the bell (shot 19)
#     mirror  MI   the stage mirror (theatre.cheval) showing her handbag with the two mugs (shot 10)
#     steps   MC_plate, MC_k0..MC_k7  the two mugs close on the step: his full, her steam thinning; P2's steam layer, alone over
#                  a transparent film with everything else held out, to lay over the plate in linear light (shot 21)
#             MH   his mug in his dent, full, no steam (shot 23)
#     grock   GK   GROCK, Gate 2's tartan judge, sliding a shortbread onto her doorstep (shot 35)
#     chair   G_dim, G_guilty, G_notguilty  Gate 2's YOU chair (camera G) with two new bulb signs in the YOU sign's style,
#                  GUILTY above YOU and NOT GUILTY below it: both dim; GUILTY lit; NOT GUILTY lit (shots 12-14)
#             V    the same camera, the easel card IF NOT GUILTY... in front of the chair, both new signs dim (shot 15; the blink
#                  is G_guilty's and G_notguilty's signs laid over it: same camera, same chair)
#     cards   card_zero, card_friday, card_friday6, card_tuesday, card_ifnot  the easel cards at 9:16 (shots 16, 18, 25, 28, 15)
#   A_guilty is Gate 2's camera A: s/g2_a.py who=gran words=GUILTY sign=rob8.
# 540 x 960, 24-32 samples, denoised; the film's floor. Every key thing inside the safe zone (x <= 475, 135 <= y <= 768 at this
# size): out/<name>_log.json says where each lands. Each key is out/<name>_<key>.png (+ .npz with npz=1).
import sys, os, json, time, math, traceback; sys.path.insert(0, os.getcwd())
import numpy as np, bpy
from mathutils import Vector, Matrix
from jl import bl, sdf as S, mats as M, garment as G
from d1 import theatre as T, props as P, flats as F, judges as J, house as HS
A = bl.args(what='bank,mirror,steps,grock,chair,cards', w=540, h=960, spp=28, cspp=24, name='k', npz=1, fuzz=2000, sb=1.5, sa=.40, dim=.35, lit=10.0)
R = math.radians; W, H = A['w'], A['h']
GRADE = dict(vignette=.26, lift=(.010, .011, .015), threshold=1.35, glow=.085, slope=1.06, power=1.10, sat=1.10, grain=.0085)   # finish2's
LOG = dict(args=A, keys={}, where={}, failed={})
YS = (.30 - 1.32 - .015) + .55                                              # the steps slid up to the bank's front (P1's bank_steps)

# ------------------------------------------------------------------------------------------------ the cameras
# key: (location, target, lens mm (24 mm sensor across), f-stop or None, focus point). 9:16, any size.
CAMERAS = {
    'TG':   ((.07, -5.6, 2.30), (.07, .30, 2.38), 100, 8.0, (.05, .10, 2.20)),         # the teller's window, square on
    'TG2':  ((.07, -5.6, 2.30), (.07, .30, 2.38), 100, 8.0, (.05, .10, 2.20)),
    'MI':   ((.15, -1.55, 1.22), (-.687, 3.005, 1.12), 40, 4.0, (-.687, 3.005, 1.12)),   # into the mirror, both sides of its frame in shot: the focus is the bag's image
    'MC':   ((.22, -2.60, 1.12), (.22, .115, 1.14), 70, 5.6, (.165, .08, .95)),        # low and close on the two mugs
    'MH':   ((-.36, -2.25, 1.32), (-.40, -.185, .80), 80, 5.6, (-.44, -.20, .80)),     # his mug in his dent
    'GK':   ((-.20, -4.00, 1.00), (.85, .10, .72), 38, 5.6, (.55, .10, .45)),         # her doorstep, GROCK reaching in from the right, all of it
    'G':    ((-.80, -1.35, -.30), (.03, -5.60, -.11), 50, .9, (0, -5.80, .45)),        # Gate 2's G (aim .13 lower, so V's card fits)
    'V':    ((-.80, -1.35, -.30), (.03, -5.60, -.11), 50, 1.4, (0, -5.40, .10)),
    'card': ((.087, -3.30, .95), (.087, 0, .79), 54, 8.0, (0, -.04, .86)),            # one easel card
}
MI_MIRROR, MI_BAG, MI_BAG_YAW = (-.30, .90, 0.0), (1.00, -.80, .80), -142.6          # the mirror's foot; the bag's bottom (on her arm)
MC_MUGS = dict(his=((0.0, .60), 140, 1, (-.02, .03), 0.0), hers=((.33, .60), 40, 2, (.02, .03), 0.0))   # (x, y on the steps), yaw, seed, lean, sink
MH_MUG = ((-.44, .30), 140, 1, .010)
GROCK = dict(at=(1.12, .02, 1.22), yaw=-90.0, lean=15.0, turn=35.0, biscuit=(.40, .10, .19))


def save_log():
    json.dump(LOG, open(f"out/{A['name']}_log.json", 'w'), indent=1)


def unit(v):
    v = np.asarray(v, float); return v / max(np.linalg.norm(v), 1e-12)


def family(o):
    out = [o]; [out.extend(family(c)) for c in o.children]; return out


def stage():
    bl.reset(); bpy.context.scene.render.use_persistent_data = True
    tm = T.build(T.materials(), foot_power=14.0, boards='calm', apron='plain')   # the film's floor (frame 0's footlights)
    for o in bpy.data.objects:
        if o.name.startswith('nail'): o['off'] = 1
    return tm, P.materials(tm)


def cam(key):
    loc, tgt, lens, fs, foc = CAMERAS[key]
    return bl.camera(loc, tgt, lens, fstop=fs, focus=foc)


def project(c, pts):
    """World points -> pixels of this render (x right, y down)."""
    sc = bpy.context.scene; sc.render.resolution_x, sc.render.resolution_y = W, H; sc.render.resolution_percentage = 100
    bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get()
    M_ = np.array(c.calc_matrix_camera(dg, x=W, y=H)) @ np.array(c.matrix_world.inverted())
    X = np.c_[np.asarray(pts, float), np.ones(len(pts))] @ M_.T; n = X[:, :3] / X[:, 3:4]
    return np.stack([(n[:, 0] + 1) / 2 * W, (1 - n[:, 1]) / 2 * H], 1)


def where(key, c, groups):
    """Log where each key thing lands, against the safe zone (x <= 950, 269 <= y <= 1536 of 1080 x 1920, scaled)."""
    k = W / 1080; out = {}
    for nm, objs in groups.items():
        pts = []
        for o in objs:
            if isinstance(o, bpy.types.Object):
                for q in family(o):
                    if q.type == 'MESH': pts += [q.matrix_world @ Vector(b) for b in q.bound_box]
            else: pts.append(o)
        if not pts: continue
        p = project(c, np.array([tuple(v) for v in pts])); x0, y0 = p.min(0); x1, y1 = p.max(0)
        out[nm] = dict(box=[round(float(v)) for v in (x0, y0, x1, y1)], safe=bool(x1 <= 950 * k and y0 >= 269 * k and y1 <= 1536 * k))
    LOG['where'][key] = out; save_log()


def shot(key, c, hide=(), spp=None, **kw):
    hs = set(q.name for o in hide for q in family(o))
    for o in bpy.data.objects:
        if o.type not in ('LIGHT', 'CAMERA'): o.hide_render = bool(o.get('off', 0)) or o.name in hs
    bpy.context.scene.camera = c; t0 = time.time()
    _, dt = bl.render(f"out/{A['name']}_{key}", W, H, spp or A['spp'], look=GRADE, save_npz=bool(A['npz']), **kw)
    LOG['keys'][key] = dict(render_s=round(dt, 1), wall_s=round(time.time() - t0, 1)); save_log()


def set_light(c=(0, .3, 1.8), k=1.0, spread=44, kelvin=4300):
    """The master's light on a whole set (P1's props_sheet): the follow spot opened wide, the footlights' glow, the wings."""
    bl.world((.030, .030, .045), .42)
    bl.light('SPOT', (-1.6, -9.8, 6.2), tuple(c), 6300 * k, bl.kelvin(kelvin), .25, spot=spread, blend=.35, name='follow')
    bl.light('SPOT', (-.2, -.9, 5.6), (-.1, 2.75, 1.5), 420 * k, (1, .50, .42), .5, spot=58, blend=1.0, name='glow_curtain')
    bl.light('AREA', (-3.0, -4.6, 2.6), tuple(c), 110 * k, bl.kelvin(4200), 1.4, name='side_fill')
    bl.light('AREA', (2.9, -4.2, 3.0), tuple(c), 60 * k, bl.kelvin(5200), 1.4, name='fill_r')
    bl.light('AREA', (0, -3.3, .22), (c[0], c[1], c[2] * .7), 110 * k, bl.kelvin(2700), 3.2, size_y=.22, name='foot_glow')
    bl.light('AREA', (-2.7, -.7, 3.2), tuple(c), 90 * k, (1, .42, .28), 1.0, name='wing_l')
    bl.light('AREA', (2.7, -.7, 3.0), tuple(c), 80 * k, bl.kelvin(5600), 1.0, name='wing_r')


def prop_light(c=(0, 0, .2), k=1.0, d=1.0, rim=1.0, foot=1.0, fill=1.0, kelvin=4300, soft=.30):
    """The theatre's light on a small thing at c (P1's props_sheet, without the glossy strip)."""
    c = np.array(c, float); bl.world((.030, .030, .045), .42)
    bl.light('SPOT', tuple(c + np.array((-2.5, -2.6, 2.4)) * d), tuple(c), 1250 * k * d * d, bl.kelvin(kelvin), soft * d, spot=34, blend=.55, name='key')
    bl.light('AREA', tuple(c + np.array((2.3, -2.7, .9)) * d), tuple(c), 16 * fill * k * d * d, bl.kelvin(5200), 1.4 * d, name='fill')
    bl.light('AREA', tuple(c + np.array((0, -2.2, -.05)) * d), tuple(c + np.array((0, 0, .15)) * d), 30 * foot * k * d * d, bl.kelvin(2700), 1.6 * d, size_y=.15 * d, name='foot_glow')
    bl.light('AREA', tuple(c + np.array((-1.7, 1.9, 1.3)) * d), tuple(c), 120 * rim * k * d * d, (1, .36, .22), .8 * d, name='rim_red')
    bl.light('AREA', tuple(c + np.array((1.6, 1.8, 1.7)) * d), tuple(c), 140 * rim * k * d * d, bl.kelvin(5400), .8 * d, name='rim_cool')
    bl.light('SPOT', (-.2, -.9, 5.6), (-.1, 2.75, 1.5), 420 * k, (1, .50, .42), .5, spot=58, blend=1.0, name='glow_curtain')


def step_light():
    """The steps in front of the bank: P1's bank_steps light (and P2's)."""
    set_light((0, .2, 1.5), kelvin=3900)
    bl.light('SPOT', (-3.2, -1.6, 1.9), (0, -.4, .70), 700, bl.kelvin(3300), .15, spot=40, blend=.5, name='step_rake')


# ------------------------------------------------------------------------------------------------ the scenes
def scene_bank():
    tm, pm = stage(); root, info = F.bank(pm, tm, y=.30)
    ring = P.teller(pm, 'ring', info['sill'], info['bell_top'], fuzz=A['fuzz'], sleeves=True)
    hover = P.teller(pm, 'hover', info['sill'], info['bell_top'], fuzz=A['fuzz'], sleeves=True)
    ban = P.banana(pm, 'tg2_banana'); D = unit((.70, .50, .51)); tip = np.array((-.12, -.22, 2.10)); s = 1.15         # her banana (frame 0's size), in from the left
    Z = unit(np.array((0, 0, 1.0)) - D[2] * D); Y = np.cross(Z, D)
    ban.matrix_world = Matrix.Translation(tuple(tip - D * .28 * s)) @ Matrix(np.stack([D, Y, Z], 1).tolist()).to_4x4() @ Matrix.Scale(s, 4)
    set_light((0, .3, 2.1)); bl.light('AREA', (-1.2, -2.6, 3.4), (0, .2, 2.3), 60, bl.kelvin(4300), .9, name='window_key')
    c = cam('TG'); bell = [o for o in bpy.data.objects if o.name.startswith('bell')]
    where('TG', c, dict(gloves=[o for o in ring if o.name.startswith('glove')], bell=bell))
    where('TG2', c, dict(gloves=[o for o in hover if o.name.startswith('glove')], bell=bell, banana_tip=[tuple(tip)]))
    shot('TG', c, hide=hover + [ban]); shot('TG2', c, hide=ring)


def scene_mirror():
    tm, pm = stage(); loc = CAMERAS['MI'][0]
    bag = P.handbag(pm, 'mi_bag'); bag.location = MI_BAG; bag.rotation_euler = (0, 0, R(MI_BAG_YAW))
    bc = np.array(MI_BAG) + (0, 0, .32)
    T.cheval(tm, MI_MIRROR, loc, bc, w=1.06, z0=.18, z1=3.22, power=0, bulb_gap=.32, bevel=.045, spots=True, glare=.05)   # camera A's mirror
    prop_light(tuple(bc), d=.9, kelvin=4600)
    for o in bpy.data.objects:
        if o.type == 'LIGHT': o.visible_glossy = False                         # no lamps in the glass
    c = cam('MI'); where('MI', c, dict(bag_image=[tuple(np.array(CAMERAS['MI'][4]) + d) for d in ((-.35, 0, -.30), (.35, 0, .45))]))
    shot('MI', c)


def dens(t):
    return 1 - .60 * min(max(t / .4667, 0.0), 1.0)                            # P2's: 1 -> .40 over the 8 pictures


def scene_steps():
    tm, pm = stage(); F.bank(pm, tm, y=.30); st = F.steps(pm); st.location = (0, YS, 0); f_st = F.steps_sdf()[0]
    mugs = {}
    for nm, ((x, y), yaw, seed, lean, sink) in MC_MUGS.items():
        kw = P.HIS if nm == 'his' else P.HERS; r_, h_ = kw['r'], kw['h']; root = P.mug(pm, 'mc_' + nm, tea=True, seed=seed, **kw)
        z, sx, sy, gap = P.seat_on(f_st, x, y, r_ * .955 - .004, sink); P.place_mug(root, x, y + YS, z, sx, sy, yaw)
        mugs[nm] = (root, (0.0, 0.0, h_ - .036), P.mug_profile(r_, h_)[2](h_ - .036) * .7, seed + 7, lean)
    (x, y), yaw, seed, sink = MH_MUG; dent = P.mug(pm, 'mh_his', tea=True, seed=seed, **P.HIS)
    z, sx, sy, gap = P.seat_on(f_st, x, y, P.HIS['r'] * .955 - .004, sink); P.place_mug(dent, x, y + YS, z, sx, sy, yaw)
    step_light()
    c = cam('MC'); bpy.context.view_layer.update()
    root, base, rr, sd, lean = mugs['hers']; Mw = np.array(root.matrix_world); b0 = Mw[:3, :3] @ np.array(base) + Mw[:3, 3]
    grid = P.LightGrid(b0 + (-.34, -.34, -.03), b0 + (.34, .34, .74), CAMERAS['MC'][0]); LOG['steam_light'] = grid.per
    where('MC', c, dict(his=[mugs['his'][0]], hers=[root])); shot('MC_plate', c, hide=[dent])
    mat = P.steam_anim_mat('mc_steam'); pts = []                               # the steam's box over all 8 pictures, for the border
    for k in range(8):
        t = k / 15
        for V_, Q_, uv_, at_ in P.steam_wisps(base, t, r=rr, seed=sd, lean=lean, dens=dens(t), alpha=A['sa'], n=4, width=1.3): pts.append(V_ @ Mw[:3, :3].T + Mw[:3, 3])
    px = project(c, np.concatenate(pts)); m_ = 16; x0, y0 = max(0, int(px[:, 0].min()) - m_), max(0, int(px[:, 1].min()) - m_); x1, y1 = min(W, int(px[:, 0].max()) + m_ + 1), min(H, int(px[:, 1].max()) + m_ + 1)
    LOG['MC_box_px'] = [x0, y0, x1, y1]; border = (x0 / W, x1 / W, 1 - y1 / H, 1 - y0 / H)
    scene_objs = [o for o in bpy.data.objects if o.type not in ('LIGHT', 'CAMERA')]
    for o in scene_objs: o.is_holdout = True                                  # the steam alone: everything else a hole in a transparent film
    for k in range(8):
        for o in [o for o in bpy.data.objects if o.get('steam')]:
            me = o.data; bpy.data.objects.remove(o); bpy.data.meshes.remove(me)
        P.mug_steam(root, base, rr, sd, lean, k / 15, dens(k / 15), grid, mat, sb=A['sb'], alpha=A['sa'], name='mc_steam')
        shot(f'MC_k{k}', c, hide=[dent], transparent=True, denoise=False, border=border); LOG['keys'][f'MC_k{k}']['t'] = round(k / 15, 4)
    for o in [o for o in bpy.data.objects if o.get('steam')]:
        me = o.data; bpy.data.objects.remove(o); bpy.data.meshes.remove(me)
    for o in scene_objs: o.is_holdout = False
    c2 = cam('MH'); where('MH', c2, dict(his_mug=[dent])); shot('MH', c2, hide=[mugs['his'][0], mugs['hers'][0]])


def reach_arm(m, root, target):
    """GROCK's right arm out to target (in GROCK's own space), a gloved fist at the end pushing: Gate 2's knock arm, reaching."""
    Sh = np.array([.385, .02, -.50]); v = np.asarray(target, float) - Sh; out = unit(np.cross(v, (0, 0, 1.0)))
    if out @ np.array([1.0, 0, 0]) < 0: out = -out
    pts = [Sh, Sh + .25 * v + out * .07 + np.array([0, 0, .02]), Sh + .50 * v + out * .10, Sh + .74 * v + out * .06, Sh + .93 * v]
    L = G.Limb([tuple(p) for p in pts], [.118, .112, .100, .092, .084], smooth=8, k=.02); ef = G.elbow_folds(L, L.L[-1] * .45, -out, amp=.016, width=.16, n=4, seed=6); sf = G.soft_folds(L, .005, seed=12)
    lo, hi = np.min(pts, 0) - .25, np.max(pts, 0) + .25
    q = bl.sculpt('g_sleeve_r', L.f, tuple(lo), tuple(hi), .010, m['leather'], disp=lambda P_, N_: ef(P_, N_) + sf(P_, N_)); q.parent = root
    e_ = np.array(L.P[-1]); T_ = unit(e_ - np.array(L.P[-5])); up_ = unit(np.cross(T_, out)); gl = M.plain('g_glove_r', (.016, .016, .019), .38, coat=.25)
    pl_ = e_ + T_ * .060; f = S.ellip(tuple(pl_), (.082, .078, .085))
    for k in range(4):                                                        # the fingers curled, knuckles leading
        z_ = .058 - .038 * k; b0 = pl_ + T_ * .030 + up_ * .034 + out * z_; b1 = pl_ + T_ * .100 + up_ * .016 + out * z_; b2 = pl_ + T_ * .118 - up_ * .046 + out * (z_ - .006)
        f = S.union(f, S.tube([tuple(b0), tuple(b1), tuple(b2)], [.026, .026, .022]), k=.008)
    q = bl.sculpt('g_fist_r', f, tuple(pl_ - .26), tuple(pl_ + .26), .0065, gl); q.parent = root
    ring = [L.P[-2] + (L.R[-2] + .004) * (np.cos(t) * L.U[-2] + np.sin(t) * L.W[-2]) for t in np.linspace(0, 2 * np.pi, 36, endpoint=False)]
    q = bl.tube_mesh('g_cuff_r', ring, .016, m['leather'], seg=10, closed=True); q.parent = root
    return pl_ + T_ * .10


def scene_grock():
    tm, pm = stage(); F.front_door(pm, tm, y=.40)
    g = GROCK; jm = J.mats(); r, h = J.grock(jm, 'soft', .10, strength=4.0 * .82, back='', crack=True, arms=(-1,))
    r.location = g['at']; r.rotation_euler = (R(g['lean']), 0, R(g['yaw'])); h.rotation_euler = (R(-6), 0, R(g['turn']))   # its face round to us
    bpy.context.view_layer.update(); Mg = np.array(r.matrix_world)
    bis = np.array(g['biscuit']); fist_w = bis + np.array([.14, -.04, .085])                      # knuckles to the biscuit's far edge
    reach_arm(jm, r, np.linalg.inv(Mg[:3, :3]) @ (fist_w - Mg[:3, 3]))
    b = P.shortbread(r=.10, th=.026); b.location = tuple(bis); b.rotation_euler = (0, 0, R(17))
    set_light((.4, .1, .8), k=.85, kelvin=4000)
    bl.light('AREA', (-.6, -1.9, 1.6), (.45, .1, .25), 40, bl.kelvin(4300), .8, name='step_key')
    l = bl.light('POINT', tuple(np.array(g['at']) + Mg[:3, :3] @ np.array([.10, -.65, 0.0])), None, 2.2, S.srgb('#ff5140'), .12, name='grock_glow'); l.visible_glossy = False
    c = cam('GK'); where('GK', c, dict(biscuit=[b], grock_face=[o for o in bpy.data.objects if o.name.startswith('grock_face')], fist=[o for o in bpy.data.objects if o.name.startswith('g_fist_r')]))
    shot('GK', c)


def house_back(spread=30, rows=8):
    """Gate 2's house behind your chair (s/g2.py, camera G): the pin audience, the floor, the far wall, the beam of the spot."""
    HS.audience(rows=rows, felt_col='#0d2f36', spread=spread, rise=.30)
    bl.bevel_box('housefloor', (30, 26, .2), T.cutting_mat('hmat'), 0, 1, loc=(0, -15.4, HS.FLOOR - .10))
    w_, t_ = M.new('farwall'); co = M.coord(t_); n_ = M.noise(t_, co, .35, 3, .6); M.out(t_, M.principled(t_, color=M.ramp(t_, n_, [(.3, S.srgb('#06141c')), (.7, S.srgb('#10303a'))]), rough=.9)); bl.bevel_box('farwall', (46, .2, 24), w_, 0, 1, loc=(0, -21, 8))
    HS.beam((2.6, -14.5, 7.2), (-.4, 0, 1.7), .10, 1.7, .035, power=1.6)


def scene_chair():
    bl.reset(); bpy.context.scene.render.use_persistent_data = True
    house_back(); m = T.materials(); ch = HS.you_chair(m, 0, HS.ROW_Y, power=10, yaw=3)
    gs, ge = P.bulb_sign([('GUILTY', .11)], .60, .22, A['dim'], 'sg_guilty'); gs.parent = ch; gs.location = (0, -.200, 1.447); gs.rotation_euler = (0, R(1.0), R(180))
    ns, ne = P.bulb_sign([('NOT', .08), ('GUILTY', .11)], .60, .34, A['dim'], 'sg_notguilty', seed=6); ns.parent = ch; ns.location = (0, -.200, .703); ns.rotation_euler = (0, R(-1.2), R(180))
    wd = m['birch'] if 'birch' in m else M.plain('sg_rod', (.5, .35, .2), .5)
    for sx in (-1, 1):                                                         # GUILTY on two dowels above YOU; NOT GUILTY hung on two hooks below it
        q = bl.tube_mesh('sg_dowel', [(sx * .25, -.214, 1.10 + .17), (sx * .25, -.214, 1.447 - .09)], .010, wd, seg=10); q.parent = ch
        q = bl.tube_mesh('sg_hook', [(sx * .25, -.214, 1.10 - .17), (sx * .25, -.214, .703 + .15)], .006, m['brass'] if 'brass' in m else wd, seg=8); q.parent = ch
    ez = F.sign(m, 'ifnot', (0, -5.05, HS.FLOOR), -168.0)                     # the vote's card, in front of the chair, turned to us
    bl.world((.016, .026, .038), .45); RY = HS.ROW_Y
    bl.light('SPOT', (.05, RY + .5, 6.6), (0, RY, -.6), 1700, bl.kelvin(4600), .10, spot=15, blend=.35, name='top'); bl.light('AREA', (-1.2, -2.6, 2.4), (0, -5.6, .2), 46, bl.kelvin(4800), 1.0, name='front')
    bl.light('AREA', (-2.4, -3.0, 1.2), (0, -5.6, 0), 24, bl.kelvin(3400), 1.2, name='fill'); bl.light('AREA', (1.8, -7.4, 1.6), (0, -5.6, .2), 60, (.55, .74, 1.0), .9, name='rim_cool'); bl.light('AREA', (-2.0, -7.2, .9), (0, -5.6, 0), 60, (1, .42, .26), .8, name='rim_warm')
    bl.light('AREA', (0, -2.0, 6.5), (0, -12, 0), 620, bl.kelvin(4000), 5.0, name='house_wash')
    bl.light('AREA', (-1.1, -3.4, .2), (0, -5.05, -.65), 26, bl.kelvin(4300), .9, name='card_key').visible_glossy = False
    bl.light('SPOT', (.04, RY + .3, 6.6), (0, RY, HS.FLOOR), 15000, bl.kelvin(4300), .08, spot=13.5, blend=.22, name='pool')
    bl.unlink_light([bpy.data.objects['pool']], [o for o in bpy.data.objects if o.type in ('MESH', 'CURVES', 'CURVE', 'FONT') and not o.name.startswith('housefloor')])
    HS.beam((.04, RY + .25, 6.6), (0, RY, HS.FLOOR), .05, .92, .16, power=2.4)
    c = cam('G'); HS.dust(CAMERAS['G'][0], 46, axis=((.04, RY - .15, 5.6), (.0, RY - .55, 1.5)), width=.42, power=.6, r=(.003, .007))
    where('G', c, dict(guilty=[gs], you=[o for o in bpy.data.objects if o.name.startswith('you_board')], not_guilty=[ns]))
    def st(a, b):                                                              # each sign's bulbs: lit or dim
        for mt, v in ((ge, a), (ne, b)):
            for n_ in mt.node_tree.nodes:
                if n_.bl_idname == 'ShaderNodeEmission': n_.inputs[1].default_value = v
    for key, a, b in (('G_dim', A['dim'], A['dim']), ('G_guilty', A['lit'], A['dim']), ('G_notguilty', A['dim'], A['lit'])):
        st(a, b); shot(key, c, hide=[ez])
    st(A['dim'], A['dim']); c2 = cam('V'); where('V', c2, dict(card=[o for o in family(ez) if o.name.startswith('ecard')], guilty=[gs], not_guilty=[ns])); shot('V', c2)


def scene_bank5():
    """P5, s03 and s19 at full quality: TG (the bell pressed), TG_up (the finger just lifted); TG2 (stopped short), TG2_reach (on its way)."""
    tm, pm = stage(); root, info = F.bank(pm, tm, y=.30); sets = {k: P.teller(pm, k, info['sill'], info['bell_top'], fuzz=A['fuzz'], sleeves=True) for k in ('ring', 'lift', 'hover', 'reach')}
    ban = P.banana(pm, 'tg2_banana'); D = unit((.70, .50, .51)); tip = np.array((-.12, -.22, 2.10)); s = 1.15
    Z = unit(np.array((0, 0, 1.0)) - D[2] * D); Y = np.cross(Z, D)
    ban.matrix_world = Matrix.Translation(tuple(tip - D * .28 * s)) @ Matrix(np.stack([D, Y, Z], 1).tolist()).to_4x4() @ Matrix.Scale(s, 4)
    set_light((0, .3, 2.1)); bl.light('AREA', (-1.2, -2.6, 3.4), (0, .2, 2.3), 60, bl.kelvin(4300), .9, name='window_key'); c = cam('TG')
    for key, k, b_ in (('TG', 'ring', False), ('TG_up', 'lift', False), ('TG2', 'hover', True), ('TG2_reach', 'reach', True)):
        shot(key, c, hide=[o for kk, v in sets.items() if kk != k for o in v] + ([] if b_ else [ban]))


CAMERAS['bag'] = ((0.0, -2.25, 1.05), (0.0, 0.0, .47), 56, 6.0, (0.0, -.10, .50))   # s10: her bag, the two mugs, straight on and big


def scene_bag():
    tm, pm = stage(); b = P.handbag(pm, 'bag'); b.rotation_euler = (0, 0, R(-6))
    prop_light((0, 0, .45), d=1.0, kelvin=4600); c = cam('bag'); where('bag', c, dict(bag=[b])); shot('bag', c)


CARDS = dict(card_zero='rob0', card_friday='fri', card_friday6='fri6', card_tuesday='tue', card_ifnot='ifnot')


def scene_cards():
    tm, pm = stage(); roots = {k: F.sign(tm, s_, (0, 0, 0)) for k, s_ in CARDS.items()}
    prop_light((0, 0, .86), k=.80, d=1.2, fill=2.0); c = cam('card')
    where('cards', c, dict(card=[o for o in family(roots['card_zero']) if o.name.startswith('ecard')]))
    for k in CARDS: shot(k, c, hide=[r_ for kk, r_ in roots.items() if kk != k], spp=A['cspp'])


SCENES = dict(bank5=scene_bank5, bag=scene_bag, bank=scene_bank, mirror=scene_mirror, steps=scene_steps, grock=scene_grock, chair=scene_chair, cards=scene_cards)
T0 = time.time(); LOG['cameras'] = {k: dict(loc=v[0], tgt=v[1], lens=v[2], fstop=v[3], focus=v[4]) for k, v in CAMERAS.items()}
for what in A['what'].split(','):
    t0 = time.time()
    try:
        SCENES[what]()
    except Exception:
        traceback.print_exc(); LOG['failed'][what] = traceback.format_exc()[-900:]
    LOG.setdefault('scene_s', {})[what] = round(time.time() - t0, 1); save_log()
LOG['total_s'] = round(time.time() - T0, 1); save_log(); bl.log('DONE', LOG['total_s'])
