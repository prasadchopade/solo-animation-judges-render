# Direction 2, the hero still: a midnight arena. One giant eye of light behind a vinyl toy; a black glass floor.
import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, bpy, math
from mathutils import Matrix, Vector
from jl import bl, sdf as S, mats as M, faces
from d2 import toyman as TM, judges as J
from d1 import theatre as T
A = bl.args(w=540, h=960, spp=48, name='d2', detail=.8, e='oath', fstop=3.2, crop='', view='hero')
bl.reset()
CAM = np.array([0.0, -12.0, 2.1]); TGT = np.array([0.0, 0.0, .72]); LENS = 66.0
fwd = (TGT - CAM) / np.linalg.norm(TGT - CAM); right = np.array([1.0, 0, 0]); up = np.cross(right, fwd); FPX = 1080 * LENS / 24


def px(x, y, d):
    return CAM + fwd * d + right * ((x - 540) / FPX * d) + up * ((960 - y) / FPX * d)


# ------------------------------------------------------------------ the eye: a wall of LED dots
def eye_image(n=1500):
    yy, xx = np.mgrid[0:n, 0:n] / n * 2 - 1; r = np.hypot(xx, yy); a = np.arctan2(yy, xx)
    k = 190; cx, cy = (np.floor(xx * k / 2) + .5) / (k / 2), (np.floor(yy * k / 2) + .5) / (k / 2); rr, aa = np.hypot(cx, cy), np.arctan2(cy, cx)
    rng = np.random.default_rng(3); st = sum(np.sin(aa * f + p) * w for f, p, w in zip(rng.integers(9, 60, 14), rng.random(14) * 6.28, rng.random(14) * .5 + .2)) / 3
    iris = np.clip((rr - .585) / .02, 0, 1) * np.clip((.915 - rr) / .03, 0, 1); lum = iris * (.20 + .12 * np.clip(st, -.5, 1) + 1.25 * np.exp(-((rr - .600) / .030) ** 2) + .30 * np.exp(-((rr - .885) / .022) ** 2))
    lum = np.maximum(lum, 1.0 * np.exp(-((rr - .965) / .012) ** 2) * .9); t = np.clip((rr - .585) / .33, 0, 1)[..., None]
    c = (1 - t) * np.array(S.srgb('#ffd24a')) + t * np.array(S.srgb('#ff3d1f')); c = c * (1 - np.clip(t * 1.4 - .6, 0, 1)) + np.array(S.srgb('#c4124f')) * np.clip(t * 1.4 - .6, 0, 1)
    dot = np.clip(1.25 - np.hypot((xx * k / 2) % 1 - .5, (yy * k / 2) % 1 - .5) * 2.6, 0, 1) ** .6
    return (np.clip(lum, 0, 1.4)[..., None] * c * dot[..., None]).astype(np.float32)


def disc(name, R, img, loc, strength):
    th = np.linspace(0, 2 * np.pi, 160, endpoint=False); V = np.vstack([[0, 0, 0], np.stack([R * np.cos(th), 0 * th, R * np.sin(th)], 1)]); Q = np.array([(0, (i + 1) % 160 + 1, i + 1) for i in range(160)]); uv = np.vstack([[.5, .5], np.stack([.5 + .5 * np.cos(th), .5 + .5 * np.sin(th)], 1)])
    m, t = M.new(name); ti = M.nd(t, 'ShaderNodeTexImage', {0: M.attr(t, 'uv2', 'Vector')}); ti.image = M.image_np(name, img); ti.extension = 'CLIP'; M.out(t, M.principled(t, color=(.004, .004, .006), rough=.25, emit=ti.outputs[0], emit_s=strength))
    o = bl.make_mesh(name, V, Q, m, uv=uv, smooth=False); o.location = loc; return o


EC = px(475, 690, 16.6); disc('eye', 2.72, eye_image(1800), tuple(EC), 2.9)
bk = M.plain('wall', (.006, .006, .010), .5); bl.bevel_box('wall', (30, .2, 16), bk, 0, 1, loc=(0, EC[1] + .4, 4))
# ------------------------------------------------------------------ floor, round stage with a running line of light
gf, t = M.new('floor'); n = M.noise(t, M.coord(t), 1.5, 4, .6); M.out(t, M.principled(t, color=(.004, .004, .007), rough=M.maprange(t, n.outputs[0], .3, .7, .20, .32), spec=.5, coat=.0, coat_rough=.2))
FLOOR = bl.bevel_box('floor', (40, 40, .2), gf, 0, 1, loc=(0, 0, -.42))
SX = px(475, 1100, 12.0)[0]; R = 1.62; zt = 0.0
top = M.plain('top', (.075, .078, .10), .34, coat=.35); STAGE = bl.lathe('stage', [(.001, zt), (R - .05, zt), (R, zt - .03), (R, -.34), (.001, -.34)][::-1], top, seg=160, loc=(SX, .1, 0))
bl.tube_mesh('edge', [(SX + (R - .015) * np.cos(a), .1 + (R - .015) * np.sin(a), zt + .004) for a in np.linspace(0, 2 * np.pi, 200, endpoint=False)], .016, M.emit('edge', (1, .42, .18), 2.6), seg=8, closed=True)
bl.tube_mesh('edge2', [(SX + (R + .02) * np.cos(a), .1 + (R + .02) * np.sin(a), -.335) for a in np.linspace(0, 2 * np.pi, 200, endpoint=False)], .012, M.emit('edge2', (1, .30, .14), 1.6), seg=8, closed=True)
from PIL import Image, ImageDraw, ImageFont
W_, H_ = 2180, 448; im = Image.new('L', (W_, H_), 0); d = ImageDraw.Draw(im); f1 = ImageFont.truetype('fonts/BarlowCondensed-Bold.ttf', 236); f2 = ImageFont.truetype('fonts/BarlowCondensed-Bold.ttf', 236)
d.text((W_ / 2, 112), 'FRANK LEE', fill=255, font=f1, anchor='mm'); d.text((W_ / 2, 330), 'HAS NEVER TOLD A LIE', fill=255, font=f2, anchor='mm')
yy, xx = np.mgrid[0:H_, 0:W_]; k = 9.6; nw_, nh_ = int(W_ / k), int(H_ / k); sm = np.asarray(im.resize((nw_, nh_), Image.BOX, box=(0, 0, nw_ * k, nh_ * k)), np.float32) / 255; sm = np.where(sm > .55, np.where(np.arange(nh_)[:, None] < nh_ / 2, 1.0, .84), 0); dm = sm[np.clip((yy // k).astype(int), 0, nh_ - 1), np.clip((xx // k).astype(int), 0, nw_ - 1)] * np.clip(1.30 - np.hypot((xx / k) % 1 - .5, (yy / k) % 1 - .5) * 2.2, 0, 1) ** .6
led = (dm[..., None] * np.where((yy < H_ / 2)[..., None], np.array(S.srgb('#ffffff')), np.array(S.srgb('#ffc95a')))).astype(np.float32); bd0, bd1 = px(167, 398, 10.6), px(783, 271, 10.6)
P_ = np.array([(bd0[0], bd0[2]), (bd1[0], bd0[2]), (bd1[0], bd1[2]), (bd0[0], bd1[2])]); by_ = bd0[1]
BOARD = bl.bevel_box('board', (bd1[0] - bd0[0] + .10, .12, bd1[2] - bd0[2] + .08), M.glossblack('bboard'), .02, 3, loc=((bd0[0] + bd1[0]) / 2, by_ + .07, (bd0[2] + bd1[2]) / 2))
mt, t = M.new('ledboard'); ti = M.nd(t, 'ShaderNodeTexImage', {0: M.attr(t, 'uv2', 'Vector')}); ti.image = M.image_np('ledboard', led); M.out(t, M.principled(t, color=(.005, .005, .008), rough=.2, emit=ti.outputs[0], emit_s=4.0))
LEDB = bl.make_mesh('ledboard', np.stack([P_[:, 0], np.full(4, by_), P_[:, 1]], 1), np.array([[0, 1, 2, 3]]), mt, uv=np.array([(0, 0), (1, 0), (1, 1), (0, 1)]), smooth=False)
for sx in (.12, .88):
    x_ = bd0[0] + (bd1[0] - bd0[0]) * sx; bl.tube_mesh('cable', [(x_, by_ + .07, bd1[2]), (x_, by_ + .07, bd1[2] + 1.5), (x_, by_ + .07, bd1[2] + 3)], .012, M.metal('cbl', (.6, .6, .65), .3), seg=8)
# ------------------------------------------------------------------ the toy
MX, MS = SX - .12, .805; MIR = np.array([SX + 1.64, 2.75, 1.62]); man, info = TM.build(A['e'], detail=A['detail'], mirror_at=(MIR - np.array([MX, 0, 0])) / MS); man.location = (MX, 0, -.035); man.scale = (MS,) * 3; man.rotation_euler = (0, math.radians(-3.5), 0)
bpy.context.view_layer.update(); hand = np.array(man.matrix_world @ (info['hand_l'] @ Vector((0, .40, 0))))
# a polished black panel standing at the edge of the stage: the mirror
m_ = MIR.copy(); Cz, Hz, Mz = CAM.copy(), np.array([MX + .03, .35, 0]), m_.copy(); Cz[2] = Hz[2] = Mz[2] = 0; nn = (Cz - Mz) / np.linalg.norm(Cz - Mz) + (Hz - Mz) / np.linalg.norm(Hz - Mz); nn /= np.linalg.norm(nn); ang = math.degrees(math.atan2(nn[0], -nn[1]))
mir, t = M.new('mirror'); M.out(t, M.principled(t, color=(.82, .83, .90), metal=1.0, rough=.008)); tg = np.array([-nn[1], nn[0], 0]); hw, z0, z1 = .60, .02, 2.90; c = np.array([m_[0], m_[1], 0])
GLASS = bl.make_mesh('mirror', np.array([c - tg * hw + [0, 0, z0], c + tg * hw + [0, 0, z0], c + tg * hw + [0, 0, z1], c - tg * hw + [0, 0, z1]]) + nn * .03, np.array([[0, 1, 2, 3]]), mir, smooth=False)
wv = M.metal('mirg', (1.0, .70, .24), .16, .06); mroot = bl.empty('mirroot', (c[0], c[1], 0)); mroot.rotation_euler = (0, 0, math.radians(ang)); mc = (z0 + z1) / 2
fr_ = bl.extrude_poly('mirframe', J.rrect(hw * 2 + .10, z1 - z0 + .10, .12) + [0, mc], .12, wv, .030, 6, holes=((J.rrect(hw * 2 - .02, z1 - z0 - .02, .07) + [0, mc])[::-1],)); fr_.parent = mroot
bk2 = bl.bevel_box('mirback', (hw * 2, .05, z1 - z0), wv, .01, 2, loc=(0, .05, mc)); bk2.parent = mroot
mst, t_ = M.new('mstreak'); tr_ = M.nd(t_, 'ShaderNodeBsdfTransparent'); em_ = M.nd(t_, 'ShaderNodeEmission', {0: (1, 1, 1, 1), 1: .9}); M.out(t_, M.nd(t_, 'ShaderNodeMixShader', {0: .075, 1: tr_, 2: em_}))
for zs_ in ():                                                              # two streaks of shine, so it's plainly glass
    k0, k1 = z1 - zs_[0], z1 - zs_[1]; sl_ = 1.55; q = bl.make_mesh('mirstreak', np.array([(-hw + .02, -.05, k0), (-hw + .02, -.05, k1), (min(hw - .02, -hw + (z1 - .02 - k1) / sl_), -.05, z1 - .02), (min(hw - .02, -hw + (z1 - .02 - k0) / sl_), -.05, z1 - .02)]), np.array([[0, 1, 2, 3]]), mst, smooth=False); q.parent = mroot; q.visible_shadow = q.visible_diffuse = q.visible_glossy = False
for sx in (-1, 1):
    ft = bl.tube_mesh('mirfoot', [(sx * (hw - .02), -.34, -.30), (sx * (hw - .02), -.02, -.20), (sx * (hw - .02), .34, -.30)], .050, wv, seg=20); ft.parent = mroot
    for yy_ in (-.34, .34):
        bd_ = bl.sculpt('mirball', S.sphere((0, 0, 0), .075), (-.1,) * 3, (.1,) * 3, .012, wv); bd_.location = (sx * (hw - .02), yy_, -.27); bd_.parent = mroot
    ps = bl.tube_mesh('mirpost', [(sx * (hw - .02), 0, -.22), (sx * (hw - .02), 0, -.1), (sx * (hw - .02), 0, z0)], .045, wv, seg=18); ps.parent = mroot
# ------------------------------------------------------------------ the desk and the four, turned round
jm = J.mats(); bx = px(475, 1480, 8.0); arc = []
dk = M.glossblack('desk', (.004, .004, .006), .07); a0 = np.linspace(-.62, .62, 60); Rd = 4.6; cy = bx[1] + Rd - .2; V = []
for z in (bx[2], bx[2] - .10):
    for rr in (Rd, Rd + .62): V.append(np.stack([SX * .5 + rr * np.sin(a0), cy - rr * np.cos(a0), np.full(60, z)], 1))
V = np.concatenate(V); i = np.arange(59); Q = np.concatenate([np.stack([i, i + 1, i + 61, i + 60], 1), np.stack([i + 60, i + 61, i + 181, i + 180], 1), np.stack([i, i + 120, i + 121, i + 1], 1)]); bl.make_mesh('desk', V, Q, dk, smooth=False)
bl.tube_mesh('deskedge', np.stack([SX * .5 + (Rd + .62) * np.sin(a0), cy - (Rd + .62) * np.cos(a0), np.full(60, bx[2] - .05)], 1), .016, M.emit('de', (.35, .60, 1), 1.6), seg=8)


VW = A['view']; Y0 = 180 if VW in ('stage', 'panel') else 0


def put(root, p, sc, yaw): root.location = [float(v) for v in p]; root.scale = (sc,) * 3; root.rotation_euler = (0, 0, math.radians(yaw + Y0))


def hd(h, *r): h.rotation_euler = [math.radians(v) for v in r]


r, h = J.clause(jm, 'polite', .12, strength=1.75); put(r, px(128, 1262, 6.25), .485, 30); hd(h, 3, -5, -30 + 14)
r, h = J.chatty(jm, 'hype', .12, strength=1.75, tail=1, mic=VW != 'hero'); put(r, px(304, 1248, 6.60), .50, 10); hd(h, 4, 5, -10 + 6)
r, (hg, hm) = J.gemmini(jm, 'wow', 'doubt', .12, strength=1.75); put(r, px(652, 1262, 6.60), .56, -6); hd(hg, 4, 8, 2); hd(hm, -2, -8, 36); hm.scale = (1.22,) * 3; hm.location = (-.295, -.04, -.015)
r, h = J.grock(jm, 'smirk', .10, strength=1.95, crack=VW != 'hero'); put(r, px(842, 1240, 6.25), .56, -8); hd(h, 2, -6, -2)
for x0, x1 in ((6, 374), (580, 948)):
    p0, p1 = px(x0, 1508, 6.02), px(x1, 1508, 6.02); bl.bevel_box('bench', (p1[0] - p0[0], .06, .30), M.glossblack('bench'), .03, 5, loc=((p0[0] + p1[0]) / 2, p0[1], p0[2] - .055)); bl.bevel_box('benchseat', (p1[0] - p0[0], 1.10, .05), M.plain('bseat', (.010, .010, .013), .6), .02, 4, loc=((p0[0] + p1[0]) / 2, p0[1] + .56, p0[2] - .16))
    if VW != 'hero':
        bl.bevel_box('benchped', ((p1[0] - p0[0]) * .62, .62, p0[2] - .185 + .32), M.plain('bped', (.012, .012, .015), .5), .03, 4, loc=((p0[0] + p1[0]) / 2, p0[1] + .58, (p0[2] - .185 - .32) / 2))
    bl.tube_mesh('benchline', [(p0[0] + .05, p0[1] - .034, p0[2] - .175), ((p0[0] + p1[0]) / 2, p0[1] - .034, p0[2] - .175), (p1[0] - .05, p0[1] - .034, p0[2] - .175)], .008, M.emit('bl', (.35, .60, 1), 1.2), seg=8)
for nm, x, col, w in (('CLAUSE', 112, '#ffd9a0', .335), ('CHATTY', 290, '#63ffb9', .315), ('GEM & MINI', 668, '#b4c2ff', .40), ('GROCK', 850, '#ff5140', .30)):
    p = px(x, 1508, 5.98); f = ImageFont.truetype('fonts/BarlowCondensed-Bold.ttf', 200); sz_ = .115; k_ = min(1.0, w * .92 / (f.getlength(nm) / 200 * sz_)); tt = bl.text('nm', nm, 'fonts/BarlowCondensed-Bold.ttf', sz_, M.emit('nm' + nm, S.srgb(col), 1.9), .004); tt.location = (p[0], p[1] - .004, p[2]); tt.scale = (k_, 1, 1)
# ------------------------------------------------------------------ your chair: clear plastic full of light
cp = px(476, 1438, 5.9); cv = TM.vinyl('chairv', S.srgb('#d8d2c4'), .28, .5); k = .50; bw, bh = .72 * k, .62 * k; by = cp[1]; bz = cp[2]; sz = bz - .60 * k; ZFL = -.32
croot = bl.empty('chairroot', (float(cp[0]), float(by), 0)); croot.rotation_euler = (0, 0, math.radians(-9))
q = bl.extrude_poly('cback', J.rrect(bw, bh, .13 * k), .10 * k, cv, .035 * k, 6); q.location = (0, 0, bz); q.parent = croot
q = bl.bevel_box('cseat', (bw * .98, .60 * k, .10 * k), cv, .045 * k, 6, loc=(0, .34 * k, sz)); q.parent = croot
for sx in (-1, 1):
    q = bl.tube_mesh('cpost', [(sx * bw * .34, .01, bz - bh / 2 + .02), (sx * bw * .34, .015, (bz - bh / 2 + sz) / 2), (sx * bw * .34, .03, sz)], .036 * k, cv, seg=18); q.parent = croot
    for yy, sp in ((.07, -.03), (.58, .05)):
        q = bl.tube_mesh('cleg', [(sx * bw * .40, yy * k, sz), (sx * bw * .43, (yy + sp * .5) * k, (sz + ZFL) / 2), (sx * bw * .47, (yy + sp) * k, ZFL)], np.array([.050, .042, .034]) * k, cv, seg=18); q.parent = croot
yt = bl.text('you', 'YOU', 'fonts/BarlowCondensed-Bold.ttf', .47 * k, M.plain('youm', (.008, .008, .012), .35, coat=.5), .014); yt.location = (0, -.052 * k, bz - .012); yt.data.space_character = 1.12; yt.parent = croot
bl.lathe('cmat', [(.001, ZFL + .012), (.38, ZFL + .012), (.39, ZFL + .006), (.39, ZFL)][::-1], M.plain('cmat', S.srgb('#20242f'), .55), seg=120, loc=(float(cp[0]), float(by) + .20, 0))
bl.tube_mesh('cring', [(float(cp[0]) + .375 * np.cos(a), float(by) + .20 + .375 * np.sin(a), ZFL + .016) for a in np.linspace(0, 2 * np.pi, 160, endpoint=False)], .009, M.emit('cring', (1, .62, .30), 1.5), seg=8, closed=True)
# ------------------------------------------------------------------ light
bl.world((.010, .011, .020), .5)
bl.light('SPOT', (cp[0] - 1.35, cp[1] - .9, 3.7), (cp[0], cp[1] + .12, .20), 400, bl.kelvin(4800), .06, spot=13.5, blend=.45, name='chairspot'); bl.light('AREA', (2.6, -4.6, 1.5), (.9, -5.8, .45), 70, (1, .55, .42), .8, name='grockrim'); bl.light('AREA', (-.6, -4.2, 3.4), tuple(MIR), 70, bl.kelvin(5600), 1.0, name='mirlight')
bl.light('SPOT', (SX - 1.7, -5.2, 5.6), (MX, 0, 1.9), 2550, bl.kelvin(5200), .35, spot=32, blend=.8, name='key')
bl.light('AREA', (SX + 1.5, 2.4, 3.8), (MX, 0, 2.0), 150, (1, .78, .60), 1.2, name='rim_r'); bl.light('AREA', (SX - 2.0, 2.2, 2.6), (MX, 0, 1.8), 190, (1, .42, .42), 1.0, name='rim_l'); bl.light('AREA', (SX, 2.6, .9), (MX, 0, .6), 70, (1, .88, .78), 1.6, name='rim_low'); bl.light('AREA', (MX - .5, -6.8, 2.75), (MX, 0, 2.35), 210, bl.kelvin(5400), 1.6, name='facefill'); bl.light('SPOT', (SX + .6, 3.4, 3.6), tuple(hand), 120, bl.kelvin(5600), .12, spot=26, blend=.8, name='handlight')
for nm_, lo_, pw_, co_, sz_ in (('judges', (-1.0, -9.0, 4.4), 195, bl.kelvin(6500), 1.4), ('judges_f', (1.6, -10.6, 2.0), 48, (.70, .80, 1), 1.4), ('jrim_l', (-2.6, -3.2, 2.2), 150, (1, .42, .18), .7), ('jrim_r', (2.8, -3.2, 2.2), 210, (1, .34, .22), .7), ('jtop', (0, -5.2, 3.4), 120, (.55, .70, 1), 2.4)):
    l_ = bl.light('AREA', lo_, (0, -5.6, .5), pw_, co_, sz_, name=nm_); pass
sp_ = bl.light('AREA', (0, -2.2, 1.3), (0, -5.6, .5), 60, (1, .50, .28), 3.2, size_y=.8, name='spill'); sp_.visible_glossy = False
for (x, y, d_, col, pw) in ((108, 1258, 5.95, '#ffd9a0', 1.4), (298, 1244, 6.3, '#63ffb9', 1.4), (850, 1240, 5.95, '#ff5140', 1.8), (690, 1180, 6.3, '#5db4ff', 1.2)):
    g = bl.light('POINT', tuple(px(x, y, d_)), None, pw, S.srgb(col), .12); g.visible_glossy = False
bm = T.beam_mat('beam', (.22, .32, 1.0), .050, 2.4); bw_ = T.beam_mat('beamw', (1, .55, .30), .050, 2.4)
for x, tx_, r1 in ((-2.6, -.6, .55), (-1.2, .5, .5), (1.5, -.3, .5), (2.9, .9, .55)): T.beam((x, 2.8, 7.2), (tx_ + x * .15, 2.2, -.3), .05, r1, bm)
T.beam((SX - 1.7, -1.6, 6.6), (MX, 0, -.2), .07, .95, bw_)
bl.unlink_light([o for o in bpy.data.objects if o.type == 'LIGHT' and o.data.type == 'AREA'], [FLOOR, BOARD, LEDB, STAGE, GLASS])
bpy.context.view_layer.update()
for o in bpy.data.objects:                                              # his raised arm stays out of the mirror
    if o.name.startswith(('t_hand', 't_arm', 't_cuff')):
        bx_ = [o.matrix_world @ Vector(c_) for c_ in o.bound_box]
        if sum(v_.x for v_ in bx_) / 8 < MX - .40: o.visible_glossy = False
cam = bl.camera(tuple(CAM), tuple(TGT), LENS, fstop=A['fstop'], focus=10.0)
for nm, q in (('top', (MX, 0, 3.3)), ('feet', (MX, 0, 0)), ('hand', tuple(hand)), ('mir', tuple(MIR))): bl.log('AT', nm, [round(v) for v in bl.project(cam, q, 1080, 1920)])
if VW != 'hero':
    if VW in ('stage', 'panel'):
        for o in bpy.data.objects:
            if o.name.startswith(('wall', 'eye', 'mir', 'medge', 'mf')): o.visible_camera = False
        bl.light('AREA', (0, -2.0, 2.2), (0, -5.6, .4), 150, (1, .62, .40), 2.0, name='st'); bl.light('AREA', (1.4, 2.4, 2.8), (MX, 0, 1.6), 110, bl.kelvin(6000), .8, name='bk')
        rng = np.random.default_rng(8)
        for i in range(60):
            q = (rng.uniform(-7, 7), rng.uniform(-24, -15), rng.uniform(-.2, 4.5)); o = bl.sculpt('ph', S.sphere((0, 0, 0), .045), (-.07,) * 3, (.07,) * 3, .014, M.emit('ph%d' % i, (.75, .85, 1), rng.uniform(5, 16))); o.location = q
        cam.location = (.62, 4.2, 2.45); tg = Vector((.48, -5.4, .55)); cam.data.lens = 38; cam.data.dof.focus_distance = 5.0; cam.data.dof.aperture_fstop = 2.2
    if VW == 'panel':
        cam.location = (-.10, -1.9, 1.50); tg = Vector((-.10, -5.8, .50)); cam.data.lens = 41; y2 = bl.text('you2', 'YOU', 'fonts/BarlowCondensed-Bold.ttf', .47 * k, M.plain('youm2', (.008, .008, .012), .35, coat=.5), .014, rot=(90, 0, 180)); y2.location = (cp[0], by + .065 * k, bz - .012); y2.data.space_character = 1.12; cam.data.dof.focus_distance = 4.0; cam.data.dof.aperture_fstop = 2.8
    if VW == 'row':
        cam.location = (-2.35, -9.4, 1.25); tg = Vector((.95, -2.6, 1.0)); cam.data.lens = 46; cam.data.dof.focus_distance = 5.0; cam.data.dof.aperture_fstop = 2.6
    cam.rotation_euler = (tg - cam.location).to_track_quat('-Z', 'Y').to_euler()
if A['view'] == 'hero': bl.safe_check(cam, prefixes=('clause_face', 'chatty_face', 'grock_face', 'gem_face', 'mini_face', 'clause2_face', 'chatty2_face', 'grock2_face', 'gem2_face', 'mini2_face', 'clause_tv', 'chatty_tv', 'grock_tv', 'gem_tv', 'mini_tv', 'ledboard', 'you', 's_skull', 't_head', 'head', 'hand_r', 's_hair', 't_hair', 'wave'))
bd = tuple(float(v) for v in A['crop'].split(',')) if A['crop'] else None
bl.render(f"out/{A['name']}", A['w'], A['h'], A['spp'], border=bd, look=dict(glow=.06, vignette=.30, power=1.18, sat=1.2))
