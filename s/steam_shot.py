# THE FRIDAY ROBBER, P2 shot B: the steam thinning (script shot 8, 30-38 s: "his dent stays empty; her steam thins"). The steps
# in front of the bank, close enough that the two mugs read: his in his dent, hers in hers, both steaming; over 8 pictures on twos
# (k = 0..7, t = k/15 s) the steam rises and thins. One Blender run, the set built once:
#   plate        the steps and mugs with no steam, whole (the shot's one finished still)
#   steam_k<k>   the steam alone: everything else a holdout, over a transparent film (premultiplied RGBA, the scene's light on it)
#   whole_k<k>   the same picture rendered in one piece, steam and all, to check the layer against (wholebox=1: only inside the
#                steam's box; nothing outside it changes, so outside it the picture is the plate)
# The steam is emission + transparency (props.steam_anim_mat), so its coverage is exact; the scene's lamps light it per point
# (light_field: each lamp's power, colour, cone and distance, its shadow by ray, scattered toward the camera like droplets do).
#   out/<name>_<picture>.npz (+ .png, graded) and out/<name>_log.json (the seconds, the box, where things land)
import sys, os, json, time, math; sys.path.insert(0, os.getcwd())
import numpy as np, bpy
from mathutils import Vector, Matrix
from jl import bl
from d1 import theatre as T, props as P, flats as F
A = bl.args(w=1080, h=1920, spp=72, name='sb', ks='0,1,2,3,4,5,6,7', whole='3', plate=1, fps=15.0, thin_s=.4667, thin_to=.40,
            sb=1.5, amb=.05, sa=.40, rise=.30, g=.35, n=4, width=1.3, margin=40, wholebox=1, calib=0, foot=14.0,
            lens=68.0, fstop=5.6, cx=-.35, cy=-4.6, cz=1.55, tx=.06, ty=-.20, tz=.98)
R = math.radians; W, H = A['w'], A['h']
GRADE = dict(vignette=.26, lift=(.010, .011, .015), threshold=1.35, glow=.085, slope=1.06, power=1.10, sat=1.10, grain=.0085)   # finish2's
LOG = dict(args=A, renders={})
YS = (.30 - 1.32 - .015) + .55                                              # the steps slid up to the bank's front (as in P1's bank_steps)
T0 = time.time()

# ------------------------------------------------------------------------------------------------ the set
bl.reset(); bpy.context.scene.render.use_persistent_data = True            # the set is built and synced once for all the pictures
tm = T.build(T.materials(), foot_power=A['foot'], boards='calm', apron='plain')   # the film's floor
pm = P.materials(tm)
bank, binfo = F.bank(pm, tm, y=.30)
st = F.steps(pm); st.location = (0, YS, 0)
f_st = F.steps_sdf()[0]                                                     # the same stone's shape, to sit the mugs on it


def seat(x, y, rf, sink=.010):
    """How a mug's foot ring (radius rf) sits in a dent at (x, y), in the steps' own space: the stone's height under the ring, the
    plane through it (the mug tips with the dish), raised until the stone pokes no more than `sink` through the foot (a dish isn't
    flat: elsewhere the foot clears it a little). Returns (z at the middle, slope x, slope y, the largest gap)."""
    a = np.linspace(0, 2 * np.pi, 64, endpoint=False); xy = np.stack([x + rf * np.cos(a), y + rf * np.sin(a)], 1)
    lo, hi = np.full(len(a), .30), np.full(len(a), 1.20)
    for _ in range(36):
        mid = (lo + hi) / 2; inside = f_st(np.concatenate([xy, mid[:, None]], 1)) < 0
        lo, hi = np.where(inside, mid, lo), np.where(inside, hi, mid)
    B = np.stack([np.ones_like(a), rf * np.cos(a), rf * np.sin(a)], 1); c = np.linalg.lstsq(B, hi, rcond=None)[0]; res = hi - B @ c
    o = res.max() - sink
    return float(c[0] + o), float(c[1]), float(c[2]), float(o - res.min())


MUGS = []                                                                   # (root, steam base, steam radius, seed, lean, name)
for nm, kw, (x, y), yaw, seed, lean in (('his', P.HIS, (-.44, .30), 140, 1, (-.02, .03)), ('hers', P.HERS, (.46, .26), 40, 2, (.02, .03))):
    r, h = kw['r'], kw['h']; z, sx, sy, gap = seat(x, y, r * .955 - .004)    # each in the middle of its own dent, handles out and back
    root = P.mug(pm, 'mug_' + nm, tea=True, seed=seed, **kw)
    n = Vector((-sx, -sy, 1.0)).normalized(); tilt = Vector((0, 0, 1)).rotation_difference(n).to_matrix().to_4x4()
    root.matrix_world = Matrix.Translation((x, y + YS, z)) @ tilt @ Matrix.Rotation(R(yaw), 4, 'Z')
    zt = h - .036; ri = P.mug_profile(r, h)[2]
    MUGS.append((root, (0.0, 0.0, zt), ri(zt) * .7, seed + 7, lean, nm))
    LOG[nm] = dict(at=[round(x, 3), round(y + YS, 3), round(z, 4)], yaw=yaw, tilt_deg=round(math.degrees(math.acos(min(1.0, n.z))), 2), gap_mm=round(gap * 1000, 1))


# ------------------------------------------------------------------------------------------------ the light (bank_steps's: the set's own)
def lights(c=(0, .2, 1.5), k=1.0, kelvin=3900, spread=44):
    bl.world((.030, .030, .045), .42)
    bl.light('SPOT', (-1.6, -9.8, 6.2), c, 6300 * k, bl.kelvin(kelvin), .25, spot=spread, blend=.35, name='follow')
    bl.light('SPOT', (-.2, -.9, 5.6), (-.1, 2.75, 1.5), 420 * k, (1, .50, .42), .5, spot=58, blend=1.0, name='glow_curtain')
    bl.light('AREA', (-3.0, -4.6, 2.6), c, 110 * k, bl.kelvin(4200), 1.4, name='side_fill')
    bl.light('AREA', (2.9, -4.2, 3.0), c, 60 * k, bl.kelvin(5200), 1.4, name='fill_r')
    bl.light('AREA', (0, -3.3, .22), (c[0], c[1], c[2] * .7), 110 * k, bl.kelvin(2700), 3.2, size_y=.22, name='foot_glow')
    bl.light('AREA', (-2.7, -.7, 3.2), c, 90 * k, (1, .42, .28), 1.0, name='wing_l')
    bl.light('AREA', (2.7, -.7, 3.0), c, 80 * k, bl.kelvin(5600), 1.0, name='wing_r')
    bl.light('SPOT', (-3.2, -1.6, 1.9), (0, -.4, .70), 700 * k, bl.kelvin(3300), .15, spot=40, blend=.5, name='step_rake')


lights()
CAM = np.array([A['cx'], A['cy'], A['cz']])
FOCUS = (.01, -.205, .80)                                                   # between the two mugs
cam = bl.camera(tuple(CAM), (A['tx'], A['ty'], A['tz']), A['lens'], fstop=A['fstop'], focus=FOCUS)
for o in bpy.data.objects:
    if o.type not in ('LIGHT', 'CAMERA'): o.hide_render = bool(o.get('off', 0))
bpy.context.view_layer.update()


# ------------------------------------------------------------------------------------------------ the steam's light
def lamps():
    out = []
    for o in bpy.context.scene.objects:
        if o.type != 'LIGHT' or o.hide_render or not o.visible_diffuse: continue
        Mw = o.matrix_world; fwd = -np.array(Mw.to_3x3().col[2]); fwd /= np.linalg.norm(fwd)
        out.append((o.name, o.data, np.array(Mw.translation), fwd, np.array(o.data.color) * o.data.energy))
    return out


def light_field(pts, g=A['g']):
    """Each lamp's light at these points (world, (N, 3)), scattered toward the camera by droplets (Henyey-Greenstein, g):
    sum of irradiance x phase, linear RGB. Shadows by a ray to each lamp (anything in the way but the lamp's own fitting)."""
    sc = bpy.context.scene; dg = bpy.context.evaluated_depsgraph_get(); tot = np.zeros((len(pts), 3)); per = {}
    wo = CAM[None] - pts; wo /= np.linalg.norm(wo, axis=1, keepdims=True)
    for name, L, Pl, fwd, pw in lamps():
        if L.type == 'SUN':
            wi = np.repeat(-fwd[None], len(pts), 0); dist = np.full(len(pts), 50.0); E = np.full(len(pts), 1.0)
        else:
            d = Pl[None] - pts; dist = np.linalg.norm(d, axis=1); wi = d / dist[:, None]; ca = (-wi) @ fwd
            if L.type == 'AREA': I = np.clip(ca, 0, None) / math.pi
            else:
                I = np.full(len(pts), 1 / (4 * math.pi))
                if L.type == 'SPOT':
                    c0 = math.cos(L.spot_size / 2); sm = max((1 - c0) * L.spot_blend, 1e-6); x = np.clip((ca - c0) / sm, 0, 1); I = I * x * x * (3 - 2 * x)
            E = I / dist ** 2
        vis = np.ones(len(pts))
        for j in np.nonzero(E > 1e-7)[0]:
            hit = sc.ray_cast(dg, Vector(pts[j]), Vector(wi[j]), distance=float(dist[j] - .06))[0]
            if hit: vis[j] = 0.0
        cs = np.sum(-wi * wo, 1)                                                # 1 = the light travels straight toward the camera
        ph = (1 - g * g) / (1 + g * g - 2 * g * cs) ** 1.5
        c = (E * vis * ph)[:, None] * pw[None]; tot += c; per[name] = [round(float(v), 4) for v in c.mean(0)]
    return tot, per


class Field:
    """The light field on a grid round one mug's steam, sampled trilinearly (the lamps and the set don't move; the steam does)."""
    def __init__(s, lo, hi, n=(8, 8, 12)):
        s.lo, s.hi, s.n = np.array(lo, float), np.array(hi, float), np.array(n)
        g = [np.linspace(s.lo[i], s.hi[i], s.n[i]) for i in range(3)]; X = np.stack(np.meshgrid(*g, indexing='ij'), -1).reshape(-1, 3)
        v, s.per = light_field(X); s.G = v.reshape(*s.n, 3)

    def __call__(s, P_):
        u = np.clip((P_ - s.lo) / (s.hi - s.lo) * (s.n - 1), 0, s.n - 1 - 1e-6); i = np.floor(u).astype(int); f = u - i; out = 0
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                    out = out + w[:, None] * s.G[i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz]
        return out


def to_world(root, V):
    Mw = np.array(root.matrix_world); return V @ Mw[:3, :3].T + Mw[:3, 3]


t1 = time.time(); FIELDS = {}
for root, base, rr, seed, lean, nm in MUGS:
    c = to_world(root, np.array([base]))[0]
    FIELDS[nm] = Field((c[0] - .34, c[1] - .34, c[2] - .03), (c[0] + .34, c[1] + .34, c[2] + .74))
    LOG[nm]['light_by_lamp'] = FIELDS[nm].per
LOG['field_s'] = round(time.time() - t1, 1)
ALB = np.array((.92, .92, .92)); AMBC = np.array(bl.kelvin(3600))
MAT = P.steam_anim_mat()


def dens(t): return 1 - (1 - A['thin_to']) * min(max(t / A['thin_s'], 0.0), 1.0) if A['thin_s'] > 0 else 1.0


def steam_at(t, sb=None, amb=None):
    """Clear the old steam, make the steam at time t on both mugs."""
    for o in [o for o in bpy.data.objects if o.get('steam')]:
        me = o.data; bpy.data.objects.remove(o); bpy.data.meshes.remove(me)
    sb = A['sb'] if sb is None else sb; amb = A['amb'] if amb is None else amb
    for root, base, rr, seed, lean, nm in MUGS:
        fl = FIELDS[nm]; li = lambda V, root=root, fl=fl: ALB * (sb * fl(to_world(root, V)) / math.pi + amb * AMBC)
        P.steam_t(root, base, t, MAT, light=li, name=f'steam_{nm}', r=rr, seed=seed, lean=lean, dens=dens(t), alpha=A['sa'], rise=A['rise'], n=A['n'], width=A['width'])
    bpy.context.view_layer.update()


def project(Pw):
    """World points -> pixels (x right, y down)."""
    sc = bpy.context.scene; sc.render.resolution_x, sc.render.resolution_y = W, H; sc.render.resolution_percentage = 100
    bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get()
    M_ = np.array(cam.calc_matrix_camera(dg, x=W, y=H)) @ np.array(cam.matrix_world.inverted())
    X = np.c_[Pw, np.ones(len(Pw))] @ M_.T; n = X[:, :3] / X[:, 3:4]
    return np.stack([(n[:, 0] + 1) / 2 * W, (1 - n[:, 1]) / 2 * H], 1)


KS = [int(v) for v in str(A['ks']).split(',') if v != '']; WH = [int(v) for v in str(A['whole']).split(',') if v != '']
pts = []
for k in sorted(set(KS + WH)):
    t = k / A['fps']
    for root, base, rr, seed, lean, nm in MUGS:
        for V, Q, uv, at in P.steam_wisps(base, t, r=rr, seed=seed, lean=lean, dens=dens(t), alpha=A['sa'], rise=A['rise'], n=A['n'], width=A['width']):
            pts.append(to_world(root, V))
px = project(np.concatenate(pts)); m = A['margin']
x0, y0 = max(0, int(px[:, 0].min()) - m), max(0, int(px[:, 1].min()) - m); x1, y1 = min(W, int(px[:, 0].max()) + m + 1), min(H, int(px[:, 1].max()) + m + 1)
BOX = (x0, y0, x1, y1); BORDER = (x0 / W, x1 / W, 1 - y1 / H, 1 - y0 / H)
LOG['box_px'] = BOX
for root, base, rr, seed, lean, nm in MUGS:
    c = project(to_world(root, np.array([(0, 0, 0), base, (0, 0, base[2] + .60)])))
    LOG[nm]['px_foot_tea_steamtop'] = [[round(float(a), 1) for a in p] for p in c]
LOG['build_s'] = round(time.time() - T0, 1); bl.log('BUILT', LOG['build_s'], 'box', BOX)
json.dump(LOG, open(f"out/{A['name']}_log.json", 'w'), indent=1)
SCENE_OBJS = [o for o in bpy.data.objects if o.type not in ('LIGHT', 'CAMERA')]


def holdout(on):
    for o in SCENE_OBJS: o.is_holdout = on


def shot(name, transparent=False, denoise=True, border=None):
    t0 = time.time()
    _, dt = bl.render(f"out/{A['name']}_{name}", W, H, A['spp'], denoise=denoise, transparent=transparent, look=GRADE, border=border)
    LOG['renders'][name] = dict(render_s=round(dt, 1), wall_s=round(time.time() - t0, 1), t=None)
    json.dump(LOG, open(f"out/{A['name']}_log.json", 'w'), indent=1)


# ------------------------------------------------------------------------------------------------ the pictures
if A['plate']:
    shot('plate')                                                             # 1. the plate: no steam yet
holdout(True)                                                               # 2. the steam alone, over a transparent film
for k in KS:
    steam_at(k / A['fps']); shot(f'steam_k{k}', transparent=True, denoise=False, border=BORDER); LOG['renders'][f'steam_k{k}']['t'] = round(k / A['fps'], 4)
if A['calib']:                                                              # (the lamps' part and the ambient part, apart, for tuning)
    steam_at(0.0, sb=1.0, amb=0.0); shot('steam_k0_lamps', transparent=True, denoise=False, border=BORDER)
    steam_at(0.0, sb=0.0, amb=1.0); shot('steam_k0_amb', transparent=True, denoise=False, border=BORDER)
holdout(False)
for k in WH:                                                                # 3. whole, for comparison
    steam_at(k / A['fps']); shot(f'whole_k{k}', border=BORDER if A['wholebox'] else None); LOG['renders'][f'whole_k{k}']['t'] = round(k / A['fps'], 4)
LOG['total_s'] = round(time.time() - T0, 1)
json.dump(LOG, open(f"out/{A['name']}_log.json", 'w'), indent=1)
bl.log('DONE', LOG['total_s'])
